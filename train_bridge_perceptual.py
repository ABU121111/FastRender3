"""Proxy-to-RGB bridge with L_latent + lambda * (LPIPS + image-gradient loss)."""

import torch
from torch.utils.checkpoint import checkpoint

from perceptual_decode import decode_for_loss
from perceptual_loss import DEFAULT_CACHE, RGBPerceptualLoss, select_frames, validate_pixel_config
from train_bridge import ProxyBridge, main


class PerceptualProxyBridge(ProxyBridge):
    def __init__(self, cfg, device, *, init_lora=None):
        if "pixel_loss" not in cfg:
            raise ValueError("The perceptual entry point requires an explicit pixel_loss configuration")
        pixel = cfg["pixel_loss"]
        self.pixel_weight = validate_pixel_config(pixel)
        super().__init__(cfg, device, init_lora=init_lora)
        self.pixel_frames = pixel.get("frames_per_video", 4)
        self.checkpoint_decoder = pixel.get("checkpoint_decoder", True)
        self.pixel_generator = torch.Generator(device=device).manual_seed(torch.initial_seed())
        self.rgb_loss = RGBPerceptualLoss(
            net=pixel.get("lpips_net", "vgg"),
            cache_dir=pixel.get("cache_dir", DEFAULT_CACHE),
            chunk_size=pixel.get("lpips_chunk_size", 1),
        ).to(device) if self.pixel_weight else None
        self.loss_components = {}

    def decoded_losses(self, latent, target_rgb, indices):
        # Preserve the complete causal history. Decoding isolated latent frames
        # would misalign RGB targets after Wan's 4x temporal compression.
        # Future latent tokens cannot affect these frames in the causal VAE.
        required_tokens = 1 + (indices[-1].item() + 3) // 4
        latent = latent[:, :, :required_tokens]
        rgb = decode_for_loss(
            self.pipe.vae, latent.to(torch.bfloat16), self.pipe.device,
            checkpoint_decoder=self.checkpoint_decoder,
        )
        rgb = rgb.index_select(2, indices)
        rgb = rgb.permute(0, 2, 1, 3, 4).flatten(0, 1)
        return torch.stack(self.rgb_loss(rgb, target_rgb))

    def training_loss(self, prediction, target, pairs):
        latent = super().training_loss(prediction, target, pairs)
        components = prediction.new_zeros(2)
        if self.pixel_weight:
            for index, pair in enumerate(pairs):
                indices = select_frames(
                    len(pair["target"]), self.pixel_frames, device=prediction.device,
                    generator=self.pixel_generator,
                )
                frames = [pair["target"][i] for i in indices.tolist()]
                # Use original RGB ground truth, not VAE-reconstructed targets.
                gt = self.pipe.preprocess_video(frames, torch_dtype=torch.float32, device=self.pipe.device)
                gt = gt.permute(0, 2, 1, 3, 4).flatten(0, 1).detach()
                # Chunk checkpoints still retain each video's temporal cache
                # and LPIPS graph. Checkpoint the complete per-video loss too,
                # so a batch holds only latent/GT inputs until backward visits
                # that video. Recompute preserves the same frames and gradients.
                terms = checkpoint(
                    self.decoded_losses, prediction[index:index + 1], gt, indices,
                    use_reentrant=False,
                ) if prediction.requires_grad else self.decoded_losses(prediction[index:index + 1], gt, indices)
                components = components + terms
            components = components / len(pairs)
        perceptual, spatial = components.unbind()
        total = latent + self.pixel_weight * (perceptual + spatial)
        self.loss_components = {
            "latent_loss": latent.detach(), "lpips_loss": perceptual.detach(),
            "grad_loss": spatial.detach(), "pixel_weighted": (total - latent).detach(),
        }
        return total


if __name__ == "__main__":
    main(bridge_class=PerceptualProxyBridge, default_config="configs/train_magpie_perceptual_b32.json")
