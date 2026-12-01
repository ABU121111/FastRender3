#!/usr/bin/env python3
"""Shared implementation for the ten editable bash launchers (standard library only)."""
import argparse
from contextlib import contextmanager
import copy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import signal
import subprocess
import sys
import time


VARIANTS = ("original", "s1000", "perceptual", "mixed")
STAGES = {"stage1": "short", "stage2": "full"}
REVISION = "607df0191a6b928694a4abb226e262a279105f3b"
TUNA = "https://pypi.tuna.tsinghua.edu.cn/simple"
SJTU = "https://mirror.sjtu.edu.cn/pytorch-wheels/cu130"


def boolean(value):
    if value.lower() not in ("true", "false"):
        raise argparse.ArgumentTypeError("布尔开关只能填 true 或 false")
    return value.lower() == "true"


def gpu_list(value):
    parts = [part.strip() for part in value.split(",")]
    if not parts or any(not part.isdecimal() for part in parts) or len(set(parts)) != len(parts):
        raise argparse.ArgumentTypeError("GPU_IDS 应为不重复的物理卡号，例如 0,1,2,3")
    return ",".join(parts)


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("此参数必须大于零")
    return number


def stage_list(value):
    selected = value.split()
    if selected not in (["stage1"], ["stage2"], ["stage1", "stage2"]):
        raise argparse.ArgumentTypeError('STAGES 只能填 "stage1"、"stage2" 或 "stage1 stage2"')
    return selected


class Settings:
    def __init__(self, args):
        for field in ("repo", "work", "env", "model", "data", "output", "cache"):
            raw = getattr(args, field)
            if not raw.strip():
                raise ValueError(f"{field} 路径不能为空")
            setattr(self, field, Path(raw).expanduser().resolve())
        self.python = self.env / "bin/python"
        self.configs = self.work / "configs"
        self.logs = self.work / "logs"
        self.tmp = self.work / "tmp"
        if not (self.repo / "configs/train_magpie_full_b32.json").is_file():
            raise ValueError(f"REPO_DIR 不是完整代码包目录：{self.repo}")

    def activate(self):
        # These are set by the launcher, never by the user's interactive shell.
        values = {
            "FASTRENDER_ROOT": self.work, "FASTRENDER_DATA_ROOT": self.data,
            "FASTRENDER_MODEL_DIR": self.model, "FASTRENDER_OUTPUT_ROOT": self.output,
            "HF_HOME": self.cache / "huggingface", "TORCH_HOME": self.cache / "torch",
            "MODELSCOPE_CACHE": self.cache / "modelscope",
            "HF_DATASETS_CACHE": self.cache / "huggingface/datasets",
            "XDG_CACHE_HOME": self.cache, "PIP_CACHE_DIR": self.cache / "pip",
            "UV_CACHE_DIR": self.cache / "uv", "TMPDIR": self.tmp,
            "HF_ENDPOINT": "https://hf-mirror.com", "FASTRENDER_DATA_SOURCES": "https://hf-mirror.com",
            "FASTRENDER_REQUIRE_LOCAL_LPIPS": "1", "TOKENIZERS_PARALLELISM": "false",
            "PYTHONUNBUFFERED": "1", "OMP_NUM_THREADS": "2",
            "PIP_CONFIG_FILE": os.devnull, "PIP_INDEX_URL": TUNA, "PIP_EXTRA_INDEX_URL": SJTU,
            "UV_INDEX_URL": TUNA, "UV_EXTRA_INDEX_URL": SJTU,
        }
        os.environ.update({key: str(value) for key, value in values.items()})
        os.chdir(self.repo)

    def make_dirs(self):
        for path in (self.work, self.data, self.configs, self.logs, self.tmp, self.cache, self.output):
            path.mkdir(parents=True, exist_ok=True)


def run(settings, command, *, log=None, gpu=None):
    env = dict(os.environ)
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = gpu
    command = [str(item) for item in command]
    print("\n执行：" + shlex.join(command), flush=True)
    stream = None
    if log:
        log.parent.mkdir(parents=True, exist_ok=True)
        stream = log.open("a", encoding="utf-8")
    started = time.monotonic()
    try:
        with subprocess.Popen(command, cwd=settings.repo, env=env, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, bufsize=1,
                              start_new_session=True) as process:
            try:
                for line in process.stdout:
                    print(line, end="", flush=True)
                    if stream:
                        stream.write(line)
                        stream.flush()
                code = process.wait()
            except BaseException:
                # Terminate this command's ranks/workers as well as its launcher.
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
                except ProcessLookupError:
                    pass
                raise
        if code:
            raise RuntimeError(f"命令失败，退出码 {code}；后续阶段未执行")
    finally:
        if stream:
            stream.close()
    print(f"本步骤耗时 {time.monotonic() - started:.1f} 秒", flush=True)


@contextmanager
def data_lock(settings):
    """Do not allow another launcher to delete shared media during training."""
    settings.data.mkdir(parents=True, exist_ok=True)
    with (settings.data / ".fastrender.lock").open("a") as file:
        try:
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("同一 DATA_DIR 已有下载/训练任务。请等它结束后再运行下一版。") from None
        yield


def make_configs(settings, gpus="0,1,2,3,4,5,6,7", accumulation=1, *, destination=None, variants=VARIANTS):
    destination = destination or settings.configs
    destination.mkdir(parents=True, exist_ok=True)
    data = settings.data / "FastRender"
    base = json.loads((settings.repo / "configs/train_magpie_full_b32.json").read_text())
    for name in variants:
        cfg = copy.deepcopy(base)
        cfg.update(model_dir=str(settings.model), dataset_dir=str(data),
                   prompt_index=str(data / "magpie_prompts.jsonl"), experiment_name=name,
                   output_dir=str(settings.output / name), expected_pairs=9600, log_every=1,
                   micro_batch_size=4, global_batch_size=4 * len(gpus.split(",")) * accumulation,
                   gradient_accumulation_steps=accumulation, save_every=100,
                   validation_every=0, validation_by_stage=True)
        cfg["validation"]["data_dir"] = str(data / "validation")
        for stage, label, count in (("short", "stage1", 9600), ("full", "stage2", 20997)):
            shards = destination / (label + "_shards.json")
            shards.write_text(json.dumps([f"{label}/train/magpie/magpie-{i:05d}.tar"
                                         for i in range(180)], indent=2) + "\n")
            cfg["curriculum"][stage].update(selected_shards=str(shards), expected_pairs=count,
                prepared_curriculum_manifest=str(data / (label + "_manifest.json")),
                output_dir=str(settings.output / name))
        cfg["selected_shards"] = cfg["curriculum"]["short"]["selected_shards"]
        if name == "s1000":
            cfg["curriculum"]["short"]["max_steps"] = 1000
        if name == "perceptual":
            cfg["pixel_loss"] = {"lambda": 0.1, "frames_per_video": 4, "lpips_chunk_size": 1,
                "checkpoint_decoder": True, "cache_dir": str(settings.cache / "torch"), "lpips_net": "vgg"}
        if name == "mixed":
            cfg["progress_schedule"] = {"values": [0, .25, .5, .75], "probabilities": [.5, .2, .2, .1]}
        (destination / (name + ".json")).write_text(json.dumps(cfg, indent=2) + "\n")
    return destination


def install(settings):
    if sys.version_info[:2] != (3, 12):
        raise RuntimeError("环境脚本顶部的 PYTHON_BIN 必须指向 Python 3.12")
    if not (settings.repo / "vendor/DiffSynth-Studio/diffsynth").is_dir():
        raise RuntimeError("缺少固定版本 DiffSynth 源码，请复制完整代码包")
    if not settings.python.is_file():
        command = [sys.executable, "-m", "venv", str(settings.env)]
        if shutil.which("uv"):
            command.append("--without-pip")
        run(settings, command)
    run(settings, [settings.python, "-c", "import sys; assert sys.version_info[:2] == (3,12), '必须使用 Python 3.12'"])
    if shutil.which("uv"):
        # Both mirrors contain torch; uv's first-index default would hide the CUDA wheel.
        run(settings, [shutil.which("uv"), "pip", "install", "--index-strategy", "unsafe-best-match",
                       "--python", settings.python, "-r", "requirements.txt"])
    else:
        run(settings, [settings.python, "-m", "ensurepip", "--upgrade"])
        run(settings, [settings.python, "-m", "pip", "install", "-r", "requirements.txt"])
    run(settings, [settings.python, "-c", "import importlib.metadata as m; import torch, torchvision; "
        "assert torch.__version__ == '2.10.0+cu130'; assert torchvision.__version__ == '0.25.0+cu130'; "
        "print('\n'.join(n+'=='+m.version(n) for n in ['torch','torchvision','diffsynth','accelerate','peft','transformers','lpips'])); "
        "print('CUDA:',torch.version.cuda,'GPU count:',torch.cuda.device_count())"])
    print("环境构建完成；无需 conda activate 或手动 export。")


def download_model(settings, workers, lpips=False):
    run(settings, [settings.python, "local/download_assets.py", "model", "--workers", workers])
    if lpips:
        run(settings, [settings.python, "local/download_lpips_cn.py"])


def prepare_shared(settings, config):
    run(settings, [settings.python, "local/download_data_index_cn.py"])
    data = settings.data / "FastRender"
    data.mkdir(parents=True, exist_ok=True)
    keys = []
    with (settings.data / "SolarRenderer-Data/train/index.jsonl").open() as file:
        for line in file:
            row = json.loads(line)
            if row["source"] == "magpie":
                keys.append(row["clip_id"].removeprefix("magpie/"))
    if len(keys) != 30597 or len(set(keys)) != 30597:
        raise RuntimeError("固定 revision 的 Magpie 样本应恰好有 30597 条")
    ordered = sorted(keys, key=lambda key: (hashlib.sha256(f"42:{key}".encode()).digest(), key))
    for label, selected in (("stage1", ordered[:9600]), ("stage2", ordered[9600:])):
        manifest = {"stage": STAGES[label], "source_count": len(keys), "source_keys": keys,
            "selected_count": len(selected), "selected_ids": selected, "split_seed": 42,
            "source_revision": REVISION}
        (data / (label + "_manifest.json")).write_text(json.dumps(manifest, indent=2) + "\n")
    if not (data / "magpie_prompts.jsonl").is_file():
        run(settings, [settings.python, "local/build_stage1_prompts.py"])
    run(settings, [settings.python, "validation.py", "--config", config])


def prepare_stage(settings, config, label, workers):
    command = [settings.python, "local/prepare_stage1_data.py", "--config", config,
               "--stage", STAGES[label], "--workers", workers]
    other = settings.data / "FastRender" / ("stage2" if label == "stage1" else "stage1")
    if other.is_dir():
        command.extend(["--reuse-excluded-from", other])
    run(settings, command, log=settings.logs / "download" / (label + ".log"))


def clean_stage(settings, label):
    if label not in STAGES:
        raise ValueError(label)
    root = settings.data / "FastRender"
    target = root / label
    if target.is_symlink():
        raise RuntimeError(f"拒绝删除软链接目录：{target}")
    if target.is_dir():
        print(f"删除可重新下载的训练媒体：{target}", flush=True)
        shutil.rmtree(target)
    (root / (label + "_ready.json")).unlink(missing_ok=True)


def download(settings, args):
    destination = make_configs(settings, destination=settings.configs / "download")
    with data_lock(settings):
        if args.download_model:
            download_model(settings, args.model_workers, lpips=args.download_lpips)
        elif args.download_lpips:
            run(settings, [settings.python, "local/download_lpips_cn.py"])
        config = destination / "original.json"
        # 'none' still prepares prompts and the five small held-out inputs for inference.
        prepare_shared(settings, config)
        labels = ["stage1", "stage2"] if args.data_stage == "both" else [args.data_stage]
        for label in labels:
            if label == "none":
                continue
            if args.delete_other_stage and len(labels) == 1:
                clean_stage(settings, "stage2" if label == "stage1" else "stage1")
            prepare_stage(settings, config, label, args.data_workers)


def checkpoint_metadata(settings, variant):
    checkpoint = settings.output / variant / "ckpt/latest.safetensors"
    if not checkpoint.exists():
        return None
    metadata = checkpoint.with_suffix(".json")
    if not metadata.is_file():
        raise RuntimeError(f"权重存在但缺少元数据：{metadata}；请使用新输出目录保留旧权重")
    return json.loads(metadata.read_text())


def validate_start(settings, args):
    metadata = checkpoint_metadata(settings, args.variant)
    if args.stages[0] == "stage1":
        if metadata and not args.overwrite_output:
            raise RuntimeError("本版本已有权重。要重训，请在训练脚本顶部设 OVERWRITE_OUTPUT=true，或换 OUTPUT_DIR。"
                               "LoRA 不含优化器状态，不能精确断点续训。")
    elif not metadata or metadata.get("stage") != "short" or not metadata.get("completed"):
        raise RuntimeError("只跑 Stage 2 时，必须已有本版本完整 Stage 1 权重；不能用 Stage 2/中途权重继续。")


def verify(settings, config, variant, label, gpu):
    run(settings, [settings.python, "local/verify_experiment.py", "--config", config,
                   "--stage", STAGES[label]], gpu=gpu,
        log=settings.logs / variant / (label + "-validation.log"))


def train(settings, args):
    config = settings.configs / (args.variant + ".json")
    gpu = args.gpus.split(",")[0]
    with data_lock(settings):
        validate_start(settings, args)  # Fail before downloading/deleting any data.
        make_configs(settings, args.gpus, args.accumulation, variants=(args.variant,))
        if args.auto_download:
            download_model(settings, args.model_workers, lpips=args.variant == "perceptual")
            prepare_shared(settings, config)
        if args.stages == ["stage2"]:
            # Always prove the Stage 1 output is complete before deleting its training media.
            verify(settings, config, args.variant, "stage1", gpu)
        for label in args.stages:
            if args.delete_other_stage and args.auto_download:
                clean_stage(settings, "stage2" if label == "stage1" else "stage1")
            if args.auto_download:
                prepare_stage(settings, config, label, args.data_workers)
            if args.smoke_test:
                kind = args.variant if args.variant in ("mixed", "perceptual") else "latent"
                command = [settings.python, "local/single_card_smoke.py", "--config", config,
                           "--stage", STAGES[label], "--variant", kind]
                if kind == "perceptual":
                    command.append("--worst-case-pixel-frames")
                run(settings, command, gpu=gpu, log=settings.logs / args.variant / (label + "-smoke.log"))
            entry = {"perceptual": "train_bridge_perceptual.py", "mixed": "train_bridge_mixed.py"}.get(
                args.variant, "train_bridge.py")
            run(settings, [settings.python, "-m", "torch.distributed.run", "--standalone", "--nnodes=1",
                           f"--nproc_per_node={len(args.gpus.split(','))}", entry, "--config", config,
                           "train", "--stage", STAGES[label]], gpu=args.gpus,
                log=settings.logs / args.variant / (label + "-train.log"))
            verify(settings, config, args.variant, label, gpu)
            if (label == "stage1" and args.delete_stage1) or (label == "stage2" and args.delete_stage2):
                clean_stage(settings, label)
    print(f"{args.variant} 已完成：{settings.output / args.variant}", flush=True)


def inference(settings, args):
    for label, path in (("PROXY_VIDEO", args.proxy), ("FIRST_FRAME", args.reference), ("LORA_PATH", args.lora)):
        if not Path(path).is_file():
            raise RuntimeError(f"{label} 文件不存在，请修改推理脚本顶部：{path}")
    if args.prompt_file:
        prompt = Path(args.prompt_file).read_text(encoding="utf-8").strip()
    else:
        prompt = args.prompt.strip()
    if not prompt:
        raise RuntimeError('PROMPT 不能为空；也可以设置 PROMPT_FILE="/实际路径/prompt.txt"')
    # Standalone rendering does not require the large training annotation file.
    # Use its padding metadata only when the user has prepared it.
    destination = make_configs(settings, destination=settings.configs / "inference", variants=(args.variant,))
    cfg = json.loads((destination / (args.variant + ".json")).read_text())
    if not Path(cfg["prompt_index"]).is_file():
        cfg["prompt_index"] = None
    config = destination / (args.variant + ".json")
    config.write_text(json.dumps(cfg, indent=2) + "\n")
    output = Path(args.video_output).expanduser().resolve()
    if output in (Path(args.proxy).resolve(), Path(args.reference).resolve(), Path(args.lora).resolve()):
        raise RuntimeError("OUTPUT_VIDEO 不能覆盖输入视频、首帧或权重")
    output.parent.mkdir(parents=True, exist_ok=True)
    command = [settings.python, "train_bridge.py", "--config", config, "render",
        "--proxy", args.proxy, "--reference", args.reference, "--prompt", prompt,
        "--lora", args.lora, "--output", output, "--steps", args.steps]
    if args.proxy_type:
        command.extend(["--proxy-type", args.proxy_type])
    run(settings, command, gpu=args.gpus, log=settings.logs / args.variant / "inference.log")
    print(f"推理完成：{output}", flush=True)


class Tee:
    def __init__(self, original, log):
        self.original, self.log = original, log

    def write(self, value):
        self.original.write(value)
        self.log.write(value)

    def flush(self):
        self.original.flush()
        self.log.flush()


def detach(settings, args):
    if not args.tmux or args.worker or os.environ.get("TMUX"):
        return False
    if not shutil.which("tmux"):
        raise RuntimeError("未安装 tmux。请安装 tmux，或在脚本顶部设 RUN_IN_TMUX=false 使用前台运行。")
    session = "fastrender-" + args.variant
    if subprocess.run(["tmux", "has-session", "-t", "=" + session], capture_output=True).returncode == 0:
        raise RuntimeError(f"tmux 会话 {session} 已存在，请先查看，勿重复启动")
    command = shlex.join([sys.executable, str(settings.repo / "launch/runner.py"), *sys.argv[1:], "--worker"])
    subprocess.run(["tmux", "new-session", "-d", "-s", session, command], check=True)
    print(f"已启动后台 tmux 会话：{session}；断开 SSH 不影响运行。\n"
          f"总日志：{settings.logs / args.variant / 'run.log'}\n"
          f"查看会话：tmux attach -t {session}")
    return True


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    for field in ("repo", "work", "env", "model", "data", "output", "cache"):
        result.add_argument("--" + field, required=True)
    commands = result.add_subparsers(dest="action", required=True)
    commands.add_parser("setup")
    dl = commands.add_parser("download")
    dl.add_argument("--data-stage", choices=("stage1", "stage2", "both", "none"), required=True)
    dl.add_argument("--download-model", type=boolean, required=True)
    dl.add_argument("--download-lpips", type=boolean, required=True)
    dl.add_argument("--delete-other-stage", type=boolean, required=True)
    tr = commands.add_parser("train")
    tr.add_argument("--variant", choices=VARIANTS, required=True)
    tr.add_argument("--gpus", type=gpu_list, required=True)
    tr.add_argument("--stages", type=stage_list, required=True)
    tr.add_argument("--accumulation", type=positive, required=True)
    for name in ("auto-download", "delete-stage1", "delete-stage2", "delete-other-stage",
                 "smoke-test", "overwrite-output", "tmux"):
        tr.add_argument("--" + name, type=boolean, required=True)
    tr.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    for command in (dl, tr):
        command.add_argument("--model-workers", type=positive, required=True)
        command.add_argument("--data-workers", type=positive, required=True)
    inf = commands.add_parser("inference")
    inf.add_argument("--variant", choices=VARIANTS, required=True)
    inf.add_argument("--gpus", type=gpu_list, required=True)
    for field in ("proxy", "reference", "prompt", "prompt-file", "lora", "video-output", "proxy-type"):
        inf.add_argument("--" + field, required=True)
    inf.add_argument("--steps", type=int, choices=(1, 2), required=True)
    return result


def main():
    def interrupted(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGHUP, interrupted)
    args = parser().parse_args()
    settings = Settings(args)
    settings.activate()
    if args.action != "setup" and not settings.python.is_file():
        raise RuntimeError("环境不存在；请先运行 bash launch/env/setup.sh，并保持各脚本 ENV_DIR 一致")
    if args.action == "train":
        validate_start(settings, args)
        if detach(settings, args):
            return
    settings.make_dirs()
    logfile = None
    old_stdout, old_stderr = sys.stdout, sys.stderr
    try:
        if args.action == "train":
            folder = settings.logs / args.variant
            folder.mkdir(parents=True, exist_ok=True)
            logfile = (folder / "run.log").open("a", encoding="utf-8", buffering=1)
            sys.stdout = Tee(old_stdout, logfile)
            sys.stderr = Tee(old_stderr, logfile)
        print(time.strftime("%Y-%m-%d %H:%M:%S") + " 开始 " + args.action, flush=True)
        {"setup": install, "download": download, "train": train, "inference": inference}[args.action](
            settings, *([] if args.action == "setup" else [args]))
    except Exception as error:
        print(f"错误：{error}", file=sys.stderr, flush=True)
        raise
    finally:
        sys.stdout, sys.stderr = old_stdout, old_stderr
        if logfile:
            logfile.close()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("任务已中断；后续阶段不会启动。", file=sys.stderr)
        sys.exit(130)
    except Exception as error:
        print(f"错误：{error}", file=sys.stderr)
        sys.exit(1)
