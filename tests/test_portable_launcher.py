"""Exercise the ten launchers, portable paths and stage transitions without a GPU/network."""
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torchvision.models import vgg16

from launch import runner
from local.download_lpips_cn import converted_state

REPO = Path(__file__).resolve().parents[1]


class PortableLauncherTests(unittest.TestCase):
    def setUp(self):
        (REPO / "output").mkdir(exist_ok=True)
        self.tmp = tempfile.TemporaryDirectory(prefix=".portable-test-", dir=REPO / "output")
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.repo = self.base / "new server/code"
        self.repo.mkdir(parents=True)
        shutil.copytree(REPO / "launch", self.repo / "launch", ignore=shutil.ignore_patterns("__pycache__"))
        (self.repo / "configs").mkdir()
        shutil.copy(REPO / "configs/train_magpie_full_b32.json", self.repo / "configs/train_magpie_full_b32.json")
        self.settings = runner.Settings(SimpleNamespace(
            repo=str(self.repo), work=str(self.base / "new work"), env=str(self.base / "new env"),
            model=str(self.base / "new models"), data=str(self.base / "new data"),
            output=str(self.base / "new outputs"), cache=str(self.base / "new cache")))
        self.args = SimpleNamespace(variant="perceptual", gpus="2,3", accumulation=4,
            stages=["stage1", "stage2"], auto_download=True, model_workers=6, data_workers=32,
            delete_other_stage=True, delete_stage1=True, delete_stage2=False, smoke_test=True,
            overwrite_output=False)

    def test_exactly_ten_scripts_pass_shell_syntax_and_need_no_exports(self):
        scripts = sorted((self.repo / "launch").rglob("*.sh"))
        self.assertEqual(len(scripts), 10)
        self.assertEqual({p.parent.name for p in scripts}, {"env", "download", "train", "inference"})
        capture = self.base / "captured.json"
        self.settings.env.joinpath("bin").mkdir(parents=True)
        fake = self.settings.python
        fake.write_text("#!" + sys.executable + "\nimport json,sys\nfrom pathlib import Path\n" +
                        "Path(" + repr(str(capture)) + ").write_text(json.dumps(sys.argv[1:]))\n")
        fake.chmod(0o755)
        env = {key: val for key, val in os.environ.items() if not key.startswith("FASTRENDER_")}
        env["FASTRENDER_ROOT"] = "/must/not/inherit"
        for script in scripts:
            subprocess.run(["bash", "-n", str(script)], check=True)
            text = script.read_text()
            # Edit only the top fields, just as a user does on another server.
            for variable, path in (("WORK_DIR", self.settings.work), ("ENV_DIR", self.settings.env),
                                   ("MODEL_DIR", self.settings.model), ("DATA_DIR", self.settings.data),
                                   ("OUTPUT_DIR", self.settings.output), ("CACHE_DIR", self.settings.cache)):
                lines = text.splitlines()
                text = "\n".join(variable + "=" + shlex.quote(str(path)) if line.startswith(variable + "=")
                                 else line for line in lines) + "\n"
            if script.parent.name == "env":
                text = "\n".join("PYTHON_BIN=" + shlex.quote(str(fake)) if line.startswith("PYTHON_BIN=")
                                 else line for line in text.splitlines()) + "\n"
            script.write_text(text)
            subprocess.run(["bash", str(script)], env=env, check=True, capture_output=True, text=True)
            args = capture.read_text()
            self.assertNotIn("/must/not/inherit", args)
            parsed = runner.parser().parse_args(json.loads(args)[1:])
            self.assertEqual(parsed.data, str(self.settings.data))
            self.assertEqual(parsed.output, str(self.settings.output))
            if script.parent.name in ("train", "inference"):
                self.assertEqual(parsed.variant, script.stem)

    def test_configs_use_new_paths_correct_variants_and_bs4(self):
        runner.make_configs(self.settings, "2,3", 4)
        for name, steps in (("original", 1500), ("s1000", 1000), ("perceptual", 1500), ("mixed", 1500)):
            cfg = json.loads((self.settings.configs / (name + ".json")).read_text())
            self.assertEqual(cfg["experiment_name"], name)
            self.assertEqual(cfg["log_every"], 1)
            self.assertEqual(cfg["global_batch_size"], 32)
            self.assertEqual(cfg["micro_batch_size"], 4)
            self.assertEqual(cfg["gradient_accumulation_steps"], 4)
            self.assertEqual(cfg["curriculum"]["short"]["max_steps"], steps)
            self.assertEqual(cfg["max_steps"], 1200)
            self.assertEqual(cfg["model_dir"], str(self.settings.model))
            self.assertEqual(cfg["dataset_dir"], str(self.settings.data / "FastRender"))
            self.assertEqual(cfg["output_dir"], str(self.settings.output / name))
            self.assertNotIn("/home/", json.dumps(cfg).replace(str(self.base), "<new-server>"))
            for stage, label in (("short", "stage1"), ("full", "stage2")):
                part = cfg["curriculum"][stage]
                shards = json.loads(Path(part["selected_shards"]).read_text())
                self.assertEqual(len(shards), 180)
                self.assertTrue(all(path.startswith(label + "/") for path in shards))
            if name == "perceptual":
                self.assertEqual(cfg["pixel_loss"]["cache_dir"], str(self.settings.cache / "torch"))
            if name == "mixed":
                self.assertEqual(cfg["progress_schedule"]["probabilities"], [.5, .2, .2, .1])

    def fake_calls(self, *, verify_failure=False):
        events = []
        def execute(settings, command, **kwargs):
            events.append(("command", [str(x) for x in command], kwargs.get("gpu")))
        def verify(settings, config, variant, label, gpu):
            events.append(("verify", label))
            if verify_failure:
                raise RuntimeError("validation failed")
        patches = [
            patch.object(runner, "download_model", side_effect=lambda *a, **k: events.append(("model",))),
            patch.object(runner, "prepare_shared", side_effect=lambda *a: events.append(("shared",))),
            patch.object(runner, "prepare_stage", side_effect=lambda s, c, l, w: events.append(("data", l))),
            patch.object(runner, "clean_stage", side_effect=lambda s, l: events.append(("clean", l))),
            patch.object(runner, "verify", side_effect=verify), patch.object(runner, "run", side_effect=execute),
        ]
        for item in patches:
            item.start()
            self.addCleanup(item.stop)
        return events

    def test_two_stage_order_validation_gate_and_gpu_selection(self):
        events = self.fake_calls()
        runner.train(self.settings, self.args)
        first_verify = events.index(("verify", "stage1"))
        first_delete = events.index(("clean", "stage1"))
        second_download = events.index(("data", "stage2"))
        self.assertLess(first_verify, first_delete)
        self.assertLess(first_delete, second_download)
        self.assertEqual(events[-1], ("verify", "stage2"))
        commands = [event for event in events if event[0] == "command"]
        self.assertEqual(len(commands), 4)  # each stage: BS4 smoke, then training
        self.assertEqual(commands[0][2], "2")
        self.assertIn("--worst-case-pixel-frames", commands[0][1])
        self.assertEqual(commands[1][2], "2,3")
        self.assertIn("--nproc_per_node=2", commands[1][1])
        self.assertIn("train_bridge_perceptual.py", commands[1][1])

    def test_failed_validation_preserves_data_and_never_starts_stage2(self):
        events = self.fake_calls(verify_failure=True)
        with self.assertRaisesRegex(RuntimeError, "validation failed"):
            runner.train(self.settings, self.args)
        self.assertNotIn(("clean", "stage1"), events)
        self.assertNotIn(("data", "stage2"), events)

    def test_offline_training_preserves_preloaded_second_stage(self):
        self.args.auto_download = False
        events = self.fake_calls()
        runner.train(self.settings, self.args)
        self.assertNotIn(("model",), events)
        self.assertNotIn(("shared",), events)
        self.assertNotIn(("clean", "stage2"), events)

    def test_existing_weights_and_invalid_stage2_fail_before_download(self):
        folder = self.settings.output / "perceptual/ckpt"
        folder.mkdir(parents=True)
        (folder / "latest.safetensors").write_bytes(b"weights")
        (folder / "latest.json").write_text(json.dumps({"stage": "full", "completed": True}))
        with patch.object(runner, "download_model") as model:
            with self.assertRaisesRegex(RuntimeError, "OVERWRITE_OUTPUT"):
                runner.train(self.settings, self.args)
            self.args.stages = ["stage2"]
            with self.assertRaisesRegex(RuntimeError, "完整 Stage 1"):
                runner.train(self.settings, self.args)
            model.assert_not_called()

    def test_stage2_only_verifies_stage1_before_cleanup(self):
        folder = self.settings.output / "perceptual/ckpt"
        folder.mkdir(parents=True)
        (folder / "latest.safetensors").write_bytes(b"weights")
        (folder / "latest.json").write_text(json.dumps({"stage": "short", "completed": True}))
        self.args.stages = ["stage2"]
        events = self.fake_calls()
        runner.train(self.settings, self.args)
        self.assertLess(events.index(("verify", "stage1")), events.index(("clean", "stage1")))
        self.assertEqual(events[-1], ("verify", "stage2"))

    def test_inference_needs_no_training_index_and_does_not_change_training_config(self):
        runner.make_configs(self.settings, "2,3", 4)
        training_config = self.settings.configs / "perceptual.json"
        previous = training_config.read_bytes()
        proxy, reference, lora, prompt_file = [self.base / name for name in
                                              ("a proxy.mp4", "first frame.png", "latest.safetensors", "prompt.txt")]
        for path in (proxy, reference, lora):
            path.write_bytes(b"input")
        prompt_file.write_text("A rainy street, with a blue cart.")
        args = SimpleNamespace(variant="perceptual", gpus="3", proxy=str(proxy), reference=str(reference),
            lora=str(lora), prompt_file=str(prompt_file), prompt="", proxy_type="graybox", steps=1,
            video_output=str(self.base / "result video.mp4"))
        with patch.object(runner, "run") as run:
            runner.inference(self.settings, args)
        cmd = [str(x) for x in run.call_args.args[1]]
        self.assertNotIn("--stage", cmd)
        self.assertIn("A rainy street, with a blue cart.", cmd)
        self.assertEqual(run.call_args.kwargs["gpu"], "3")
        cfg = json.loads(Path(cmd[cmd.index("--config") + 1]).read_text())
        self.assertIsNone(cfg["prompt_index"])
        self.assertEqual(training_config.read_bytes(), previous)

    def test_cleanup_removes_only_stage_media_and_rejects_symlink(self):
        data = self.settings.data / "FastRender"
        (data / "stage1/train").mkdir(parents=True)
        (data / "stage1/train/a.tar").write_bytes(b"data")
        for name in ("magpie_prompts.jsonl", "stage1_manifest.json", "stage1_ready.json"):
            (data / name).write_text("{}")
        (data / "validation").mkdir()
        runner.clean_stage(self.settings, "stage1")
        self.assertFalse((data / "stage1").exists())
        self.assertFalse((data / "stage1_ready.json").exists())
        self.assertTrue((data / "magpie_prompts.jsonl").is_file())
        self.assertTrue((data / "stage1_manifest.json").is_file())
        self.assertTrue((data / "validation").is_dir())
        (data / "stage1").symlink_to(self.settings.output, target_is_directory=True)
        with self.assertRaisesRegex(RuntimeError, "软链接"):
            runner.clean_stage(self.settings, "stage1")

    def test_bad_gpu_and_stage_arguments_are_rejected(self):
        for value in ("0,0", "0,,1", "-1"):
            with self.assertRaises(Exception):
                runner.gpu_list(value)
        for value in ("stage2 stage1", "short", "stage1 stage1"):
            with self.assertRaises(Exception):
                runner.stage_list(value)

    def test_vgg_conversion_matches_torchvision_keys_and_shapes(self):
        with torch.device("meta"):
            original = vgg16(weights=None).state_dict()
        renamed = {}
        mapping = {"classifier.0": "pre_logits.fc1", "classifier.3": "pre_logits.fc2", "classifier.6": "head.fc"}
        for key, tensor in original.items():
            prefix, field = key.rsplit(".", 1)
            if prefix in mapping:
                if field == "weight" and prefix == "classifier.0":
                    tensor = tensor.view(4096, 512, 7, 7)
                elif field == "weight" and prefix == "classifier.3":
                    tensor = tensor.view(4096, 4096, 1, 1)
                renamed[mapping[prefix] + "." + field] = tensor
            else:
                renamed[key] = tensor
        restored = converted_state(renamed)
        self.assertEqual(set(restored), set(original))
        for key, tensor in original.items():
            self.assertEqual(restored[key].shape, tensor.shape)
        self.assertIs(restored["features.0.weight"], renamed["features.0.weight"])


if __name__ == "__main__":
    unittest.main()
