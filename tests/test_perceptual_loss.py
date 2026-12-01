"""CPU checks for loss values, masking, and the gradient path through decoding."""

import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from perceptual_loss import RGBPerceptualLoss, gradient_loss, select_frames, validate_pixel_config
from perceptual_decode import decode_for_loss
from diffsynth.models.wan_video_vae import VideoVAE38_
from train_bridge import endpoint_loss, main
from train_bridge_perceptual import PerceptualProxyBridge
from launch.runner import Settings, make_configs


class FeatureMetric(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Conv2d(3, 4, 3, padding=1)
        self.dropout = nn.Dropout()

    def forward(self, prediction, target):
        difference = self.features(prediction) - self.features(target)
        return self.dropout(difference).square().mean(dim=(1, 2, 3), keepdim=True)


class TinyDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = nn.Conv3d(3, 3, 1)
        self.lengths = []

    def single_decode(self, latent, device):
        self.lengths.append(latent.shape[2])
        latent = latent.float()
        tail = latent[:, :, 1:].repeat_interleave(4, dim=2) + .1 * latent[:, :, :1]
        return self.projection(torch.cat((latent[:, :, :1], tail), dim=2)).tanh()


class TinyBridge(PerceptualProxyBridge):
    def __init__(self, *, checkpoint_decoder=True, weight=.1):
        nn.Module.__init__(self)
        self.model_frames = 5
        self.pixel_weight = weight
        self.pixel_frames = 4
        self.pixel_generator = torch.Generator().manual_seed(71)
        self.checkpoint_decoder = checkpoint_decoder
        self.decoder = TinyDecoder().requires_grad_(False).eval()
        self.pipe = SimpleNamespace(vae=self.decoder, device=torch.device("cpu"))
        self.pipe.preprocess_video = lambda frames, **kw: torch.stack(frames, dim=1).unsqueeze(0)
        self.rgb_loss = RGBPerceptualLoss(metric=FeatureMetric(), chunk_size=2)
        self.loss_components = {}


class PerceptualLossTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_gradient_loss_matches_edges_instead_of_forcing_sharpness(self):
        target = torch.zeros(1, 3, 64, 64)
        target[..., 32:] = 1
        self.assertEqual(gradient_loss(target, target).item(), 0)
        self.assertEqual(gradient_loss(target + .5, target).item(), 0)
        blurred = torch.nn.functional.avg_pool2d(target, 5, stride=1, padding=2)
        self.assertGreater(gradient_loss(blurred, target).item(), 0)

    def test_frozen_features_receive_no_grads_but_predictions_do(self):
        criterion = RGBPerceptualLoss(metric=FeatureMetric(), chunk_size=2).train()
        self.assertFalse(criterion.metric.training)
        self.assertTrue(all(not p.requires_grad for p in criterion.parameters()))
        prediction = torch.randn(3, 3, 64, 64, requires_grad=True)
        target = torch.randn_like(prediction, requires_grad=True)
        perceptual, spatial = criterion(prediction, target)
        self.assertEqual(perceptual.ndim, 0)
        perceptual.backward(retain_graph=True)
        self.assertGreater(prediction.grad.abs().sum().item(), 0)
        self.assertIsNone(target.grad)
        self.assertTrue(all(p.grad is None for p in criterion.parameters()))
        self.assertTrue(torch.isfinite(spatial))
        expected = criterion.metric(prediction, target.detach()).mean()
        self.assertTrue(torch.allclose(perceptual, expected, rtol=1e-6))

    def test_frame_selection_excludes_anchor_padding_and_keeps_model_rng(self):
        generator = torch.Generator().manual_seed(7)
        before = torch.random.get_rng_state().clone()
        indices = select_frames(4, 20, device="cpu", generator=generator)
        self.assertEqual(indices.tolist(), [1, 2, 3])
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))

    def inputs(self):
        prediction = (torch.randn(2, 3, 2, 64, 64) * .1).requires_grad_()
        target = torch.randn_like(prediction) * .1
        # The last decoded frame is padding and must not be sampled.
        pairs = [{"target": [torch.rand(3, 64, 64) * 2 - 1 for _ in range(4)]} for _ in range(2)]
        return prediction, target, pairs

    def test_loss_formula_and_decoder_checkpoint_preserve_gradients(self):
        torch.manual_seed(37)
        model = TinyBridge(checkpoint_decoder=False)
        checkpointed = TinyBridge(checkpoint_decoder=True)
        checkpointed.load_state_dict(model.state_dict())
        prediction, target, pairs = self.inputs()
        loss = model.training_loss(prediction, target, pairs)
        terms = model.loss_components
        expected = terms["latent_loss"] + .1 * (terms["lpips_loss"] + terms["grad_loss"])
        self.assertTrue(torch.allclose(loss.detach(), expected))
        self.assertGreater(terms["pixel_weighted"].item(), 0)
        loss.backward()
        first_gradient = prediction.grad.clone()
        prediction.grad = None
        other_loss = checkpointed.training_loss(prediction, target, pairs)
        other_loss.backward()
        self.assertTrue(torch.allclose(loss, other_loss, rtol=1e-6))
        self.assertTrue(torch.allclose(prediction.grad, first_gradient, rtol=1e-5, atol=1e-7))
        self.assertTrue(torch.isfinite(prediction.grad).all())
        self.assertTrue(all(p.grad is None for p in model.decoder.parameters()))
        self.assertTrue(all(length == 2 for length in model.decoder.lengths))

    def test_zero_weight_exactly_recovers_baseline_without_decoding(self):
        model = TinyBridge(weight=0)
        prediction, target, pairs = self.inputs()
        loss = model.training_loss(prediction, target, pairs)
        expected = endpoint_loss(prediction, target, 5, [4, 4])
        self.assertTrue(torch.equal(loss, expected))
        loss.backward()
        self.assertEqual(model.decoder.lengths, [])

    def test_whole_video_loss_checkpoint_preserves_values_and_latent_gradients(self):
        torch.manual_seed(81)
        model = TinyBridge()
        prediction, target, pairs = self.inputs()
        initial_rng = model.pixel_generator.get_state()
        with patch('train_bridge_perceptual.checkpoint', side_effect=lambda fn, *args, **kw: fn(*args)):
            reference = model.training_loss(prediction, target, pairs)
            reference_gradient = torch.autograd.grad(reference, prediction)[0]
        model.pixel_generator.set_state(initial_rng)
        with patch('train_bridge_perceptual.checkpoint', wraps=checkpoint) as checked:
            result = model.training_loss(prediction, target, pairs)
            gradient = torch.autograd.grad(result, prediction)[0]
        self.assertEqual(checked.call_count, len(pairs))
        self.assertTrue(torch.allclose(result, reference, rtol=1e-6, atol=1e-7))
        self.assertTrue(torch.allclose(gradient, reference_gradient, rtol=1e-5, atol=1e-7))

    def test_wan_causal_chunk_checkpoints_match_original_decode_and_backward(self):
        torch.manual_seed(17)
        # The actual Wan2.2 decoder implementation, with smaller channel widths
        # for a CPU check. Three latent tokens exercise both initial and reused
        # temporal caches, including the special first-chunk behavior.
        model = VideoVAE38_(dim=4, dec_dim=4, num_res_blocks=1).requires_grad_(False).eval()
        scale = [torch.zeros(48), torch.ones(48)]
        vae = SimpleNamespace(
            model=model, scale=scale,
            single_decode=lambda x, device: model.decode(x, scale).clamp(-1, 1),
        )
        latent = (torch.randn(1, 48, 3, 4, 4) * .1).requires_grad_()
        reference = decode_for_loss(vae, latent, "cpu", checkpoint_decoder=False)
        reference_grad = torch.autograd.grad(reference[:, :, 1:].square().mean(), latent)[0]
        recomputed = decode_for_loss(vae, latent, "cpu", checkpoint_decoder=True)
        recomputed_grad = torch.autograd.grad(recomputed[:, :, 1:].square().mean(), latent)[0]
        self.assertEqual(reference.shape, (1, 3, 9, 64, 64))
        self.assertTrue(torch.allclose(reference, recomputed, rtol=1e-5, atol=1e-6))
        self.assertTrue(torch.allclose(reference_grad, recomputed_grad, rtol=1e-4, atol=1e-6))

    def test_variant_configs_keep_requested_batches(self):
        root = Path(__file__).resolve().parents[1]
        base = json.loads((root / "configs/train_magpie_full_b32.json").read_text())
        with tempfile.TemporaryDirectory() as directory:
            temporary = Path(directory)
            settings = Settings(SimpleNamespace(repo=str(root), work=str(temporary / "work"),
                env=str(temporary / "env"), model=str(temporary / "model"),
                data=str(temporary / "data"), output=str(temporary / "output"),
                cache=str(temporary / "cache")))
            config_dir = make_configs(settings, destination=temporary / "configs", variants=("perceptual",))
            variant = json.loads((config_dir / "perceptual.json").read_text())
        pixel = variant.pop("pixel_loss")
        self.assertEqual(base.pop("micro_batch_size"), 4)
        self.assertEqual(base.pop("global_batch_size"), 32)
        self.assertEqual(variant.pop("micro_batch_size"), 4)
        self.assertEqual(variant.pop("global_batch_size"), 32)
        for key in ("width", "height", "frames", "fps", "bridge_sigma", "lora_rank", "lora_targets", "seed", "gradient_accumulation_steps"):
            self.assertEqual(base[key], variant[key], key)
        self.assertEqual(base["gradient_accumulation_steps"], 1)
        self.assertEqual(validate_pixel_config(pixel), .1)
        for invalid in ({"lambda": float("nan")}, {"lambda": -1}, {"frames_per_video": 0}):
            with self.assertRaises(ValueError):
                validate_pixel_config(invalid)

    def test_wrong_entry_point_cannot_silently_ignore_pixel_loss(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as directory:
            temporary = Path(directory)
            settings = Settings(SimpleNamespace(repo=str(root), work=str(temporary / "work"),
                env=str(temporary / "env"), model=str(temporary / "model"),
                data=str(temporary / "data"), output=str(temporary / "output"),
                cache=str(temporary / "cache")))
            config_dir = make_configs(settings, destination=temporary / "configs", variants=("perceptual",))
            config = config_dir / "perceptual.json"
            with patch("sys.argv", ["train_bridge.py", "--config", str(config), "preflight"]):
                with self.assertRaisesRegex(ValueError, "requires train_bridge_perceptual"):
                    main()
        with self.assertRaisesRegex(ValueError, "explicit pixel_loss"):
            PerceptualProxyBridge({}, "cpu")


if __name__ == "__main__":
    unittest.main()
