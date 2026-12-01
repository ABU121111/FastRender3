"""Check replacement and failure behavior without loading Wan or using a GPU."""

import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import torch
from safetensors.torch import load_file

from artifacts import OUTPUT_ROOT, checkpoint_path, save_latest_checkpoint
from train_bridge import ProxyBridge, load_config
import validation


class TinyBridge:
    export_lora = ProxyBridge.export_lora

    def __init__(self):
        self.pipe = SimpleNamespace(dit=torch.nn.Linear(2, 1))


class OutputRetentionTests(unittest.TestCase):
    def setUp(self):
        OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(prefix=".test-output-", dir=OUTPUT_ROOT)
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.cfg = {"output_dir": str(self.root), "stage": "short"}

    def test_checkpoint_replaced_across_stages(self):
        model = TinyBridge()
        path = save_latest_checkpoint(model, self.cfg, 1500, completed=True)
        old_digest = hashlib.sha256(path.read_bytes()).hexdigest()
        with torch.no_grad():
            model.pipe.dit.weight.add_(1)
        self.cfg["stage"] = "full"
        self.assertEqual(path, save_latest_checkpoint(model, self.cfg, 100))
        self.assertEqual(list(path.parent.glob("*.safetensors")), [path])
        state = json.loads((path.parent / "latest.json").read_text())
        self.assertEqual(state["stage"], "full")
        self.assertEqual(state["optimizer_step"], 100)
        self.assertFalse(state["completed"])
        self.assertEqual(state["sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
        self.assertNotEqual(old_digest, state["sha256"])
        self.assertTrue(torch.equal(load_file(path)["weight"], model.pipe.dit.weight))

    def test_failed_export_preserves_previous_checkpoint_and_metadata(self):
        model = TinyBridge()
        path = save_latest_checkpoint(model, self.cfg, 100)
        original = {p.name: p.read_bytes() for p in path.parent.iterdir()}
        with patch("train_bridge.save_file", side_effect=OSError("simulated export failure")):
            with self.assertRaises(OSError):
                save_latest_checkpoint(model, self.cfg, 200)
        self.assertEqual(original, {p.name: p.read_bytes() for p in path.parent.iterdir()})

    def test_legacy_config_outputs_redirect_and_stage_handoff_path_matches(self):
        config = self.root / "legacy.json"
        config.write_text(json.dumps({
            "output_dir": "/old/output",
            "curriculum": {
                "segments_per_video": 5,
                "short": {"frames": 33, "output_dir": "/old/short"},
                "full": {"output_dir": "/old/full"},
            },
        }))
        for stage in (None, "short", "full"):
            cfg = load_config(config, stage)
            self.assertEqual(Path(cfg["output_dir"]), OUTPUT_ROOT)
        full = load_config(config, "full")
        self.assertEqual(Path(full["init_lora"]), checkpoint_path(OUTPUT_ROOT))

    def validation_setup(self):
        model = MagicMock()
        model.training = True
        model.render.return_value = [object(), object()]
        cfg = {"width": 576, "height": 320, "frames": 2, "fps": 24,
               "stage": "full", "default_proxy_type": "graybox"}

        def save_video(frames, path, **kwargs):
            Path(path).write_bytes(b"video content")

        for name, kwargs in (
            ("read_clip", {"return_value": ([object(), object()], [0, 1 / 24])}),
            ("read_ref", {"return_value": object()}),
            ("save_video", {"side_effect": save_video}),
        ):
            patcher = patch.object(validation, name, **kwargs)
            patcher.start()
            self.addCleanup(patcher.stop)
        return model, cfg

    def test_experiments_handoff_only_their_own_checkpoint(self):
        for name in ('s1000', 'perceptual', 'mixed'):
            config = self.root / f'{name}.json'
            config.write_text(json.dumps({
                'experiment_name': name,
                'curriculum': {'segments_per_video': 5, 'short': {'frames': 33}, 'full': {}},
            }))
            short, full = load_config(config, 'short'), load_config(config, 'full')
            self.assertEqual(Path(short['output_dir']), OUTPUT_ROOT/name)
            self.assertEqual(full['output_dir'], short['output_dir'])
            self.assertEqual(Path(full['init_lora']), checkpoint_path(OUTPUT_ROOT/name))
        config.write_text(json.dumps({'experiment_name': '../escaped'}))
        with self.assertRaises(ValueError):
            load_config(config)

    def case(self, name):
        return (f"magpie/{name}", self.root / "input" / name, "scene description", "graybox")

    def test_validation_replaced_without_stale_videos_or_step_directories(self):
        model, cfg = self.validation_setup()
        validation.save_validation_videos(model, cfg, [self.case("first"), self.case("second")], self.root, 100)
        validation.save_validation_videos(model, cfg, [self.case("third")], self.root, 200)
        folder = self.root / "validation"
        self.assertEqual({p.name for p in folder.iterdir()}, {"01_third.mp4", "cases.json"})
        state = json.loads((folder / "cases.json").read_text())
        self.assertEqual(state["optimizer_step"], 200)
        self.assertEqual(state["lora"], str(checkpoint_path(self.root)))
        self.assertEqual(state["cases"][0]["id"], "magpie/third")
        self.assertFalse(list(self.root.glob(".validation-*")))

    def test_failed_validation_preserves_the_previous_complete_set(self):
        model, cfg = self.validation_setup()
        validation.save_validation_videos(model, cfg, [self.case("previous")], self.root, 100)
        folder = self.root / "validation"
        original = {p.name: p.read_bytes() for p in folder.iterdir()}
        model.render.side_effect = [[object(), object()], RuntimeError("simulated render failure")]
        with self.assertRaises(RuntimeError):
            validation.save_validation_videos(model, cfg, [self.case("new"), self.case("failure")], self.root, 200)
        self.assertEqual(original, {p.name: p.read_bytes() for p in folder.iterdir()})
        self.assertFalse(list(self.root.glob(".validation-*")))
        model.train.assert_called_with(True)

    def test_final_validation_for_each_stage_is_preserved(self):
        model, cfg = self.validation_setup()
        cfg.update(stage='short', validation_by_stage=True)
        validation.save_validation_videos(model, cfg, [self.case('short')], self.root, 1000)
        first = self.root/'validation/stage1/01_short.mp4'
        content = first.read_bytes()
        cfg['stage'] = 'full'
        validation.save_validation_videos(model, cfg, [self.case('full')], self.root, 1200)
        self.assertEqual(first.read_bytes(), content)
        self.assertTrue((self.root/'validation/stage2/01_full.mp4').is_file())


if __name__ == "__main__":
    unittest.main()
