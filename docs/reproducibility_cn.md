# FastRender：复制到另一台服务器后直接运行

**只改 bash 顶部的路径和参数，每项任务一条命令。不需要 export，不需要激活环境，不需要在命令后填写参数。** 修改一次后会保存在脚本中，下次直接运行同一条命令。

请复制完整的 `fastrender-portable.tar.gz` 并解压。不能只复制 bash：它们会调用包内 Python 代码和随包固定版本的 DiffSynth 源码。代码包不含环境、模型、视频数据或训练权重；已有权重可另行复制，并在推理脚本顶部指定 `LORA_PATH`。

## 1. 正好十个 bash，分四个目录

```text
fastrender/
├── launch/
│   ├── env/
│   │   └── setup.sh
│   ├── download/
│   │   └── download.sh
│   ├── train/
│   │   ├── original.sh
│   │   ├── s1000.sh
│   │   ├── perceptual.sh
│   │   └── mixed.sh
│   ├── inference/
│   │   ├── original.sh
│   │   ├── s1000.sh
│   │   ├── perceptual.sh
│   │   └── mixed.sh
│   └── runner.py             # 公共实现，由 bash 自动调用，不用直接运行
├── requirements.txt          # 固定版本的完整运行依赖
├── vendor/DiffSynth-Studio/  # 固定 commit 的依赖源码
└── docs/reproducibility_cn.md
```

下表命令在解压出的 `fastrender/` 目录执行。也可以从任意目录用 bash 加脚本绝对路径运行。

| 脚本用途 | 一条启动命令 |
| --- | --- |
| 构建环境 | `bash launch/env/setup.sh` |
| 国内下载模型、数据 | `bash launch/download/download.sh` |
| 原版训练 | `bash launch/train/original.sh` |
| 第一阶段 1000 步版训练 | `bash launch/train/s1000.sh` |
| 感知损失版训练 | `bash launch/train/perceptual.sh` |
| 混合时间版训练 | `bash launch/train/mixed.sh` |
| 原版推理 | `bash launch/inference/original.sh` |
| 第一阶段 1000 步版推理 | `bash launch/inference/s1000.sh` |
| 感知损失版推理 | `bash launch/inference/perceptual.sh` |
| 混合时间版推理 | `bash launch/inference/mixed.sh` |

## 2. 路径只在各 bash 顶部修改

每个脚本最上面都列有同一组路径，支持含空格的目录。默认都在解压目录内，可以直接使用。需要分盘时把对应项改成实际绝对路径，并让要一起使用的脚本保持一致。

| 变量 | 内容 | 默认位置 |
| --- | --- | --- |
| `REPO_DIR` | 解压出的代码目录 | 根据脚本位置自动定位，通常不用改 |
| `WORK_DIR` | 配置、日志、临时文件 | 代码目录 |
| `ENV_DIR` | Python 虚拟环境 | `$WORK_DIR/.venv` |
| `MODEL_DIR` | Wan 模型文件 | `$WORK_DIR/model/Wan2.2-TI2V-5B` |
| `DATA_DIR` | 数据总目录，其下自动创建 FastRender 等子目录 | `$WORK_DIR/data` |
| `OUTPUT_DIR` | 权重、验证、推理结果 | `$WORK_DIR/output` |
| `CACHE_DIR` | Torch、ModelScope、安装包等缓存 | `$WORK_DIR/cache` |

例如 `MODEL_DIR="/data/models/Wan2.2-TI2V-5B"`、`DATA_DIR="/data/datasets"`。`MODEL_DIR` 应直接指向含 Wan 模型文件和 `google/umt5-xxl` 的目录；`DATA_DIR` 是总目录，不要再额外附加 `/FastRender`。

不需要修改 JSON 配置。脚本自动生成新服务器的绝对路径配置，保存到 `$WORK_DIR/configs/`；下载和推理配置分别在其 `download/`、`inference/` 子目录，不覆盖训练配置。

## 3. 环境和国内下载

推荐 Linux x86_64、Python 3.12、8 张 H100 80GB。服务器应已安装支持 CUDA 13.0 的 NVIDIA 驱动。环境脚本创建独立虚拟环境，不修改系统 Python 或驱动。把脚本顶部的 `PYTHON_BIN` 设成已安装的 Python 3.12 命令或绝对路径。

主要版本：Torch **2.10.0+cu130**、TorchVision **0.25.0+cu130**、DiffSynth-Studio **2.2.3**、accelerate **1.16.0**、peft **0.22.0**、transformers **5.18.0**、LPIPS **0.1.4**。其余精确版本见根目录 `requirements.txt`。DiffSynth 固定 commit 为 `4f67cdf053341ee19a1995b99f3edce76ec11d1c`。

下载脚本默认 `DOWNLOAD_MODEL=true`、`DOWNLOAD_LPIPS=true`、`DATA_STAGE="stage1"`，一次准备四版共用模型、感知版的 VGG16、训练索引、prompt、5 个验证输入和 Stage 1 训练媒体。已有且校验通过的文件会跳过，分片支持断点下载。

`DATA_STAGE` 可改为 `stage2`、`both` 或 `none`。`none` 仍会准备公共索引、prompt、验证输入，但不下训练视频；`both` 会同时占用两阶段空间。`DELETE_OTHER_STAGE=true` 可在只下单阶段前清掉另一阶段训练媒体，默认关闭。

| 内容 | 国内来源 |
| --- | --- |
| 普通 Python 包 | 清华 PyPI 镜像 |
| CUDA PyTorch wheel | 上海交大 PyTorch 镜像 |
| Wan DiT、VAE、UMT5、tokenizer | ModelScope：`Wan-AI/Wan2.2-TI2V-5B`，按附带清单校验 SHA256 |
| DiffSynth 源码 | 随包附带，不需访问 GitHub |
| SolarRenderer 数据 | `hf-mirror.com`，固定 revision `607df0191a6b928694a4abb226e262a279105f3b` |
| LPIPS 的 VGG16 | `hf-mirror.com/timm/vgg16.tv_in1k` 固定 revision；校验并转换为 torchvision 格式 |

未确认有可替代的 ModelScope 数据集镜像，因此数据走国内 HF 镜像。LPIPS 的小型线性校准权重随 `lpips` 包提供，训练不会隐式从国外下载 VGG。

## 4. 一个训练脚本完成两阶段和验证

| 版本 | 区别 | Stage 1 步数 | Stage 2 步数 | 底层训练代码 |
| --- | --- | ---: | ---: | --- |
| `original` | 原版 latent MSE，progress=0 占 75%、0.5 占 25% | 1500 | 1200 | `train_bridge.py` |
| `s1000` | 仅缩短 Stage 1 | 1000 | 1200 | `train_bridge.py` |
| `perceptual` | latent + 0.1 × (LPIPS + spatial gradient L1) | 1500 | 1200 | `train_bridge_perceptual.py` |
| `mixed` | progress=0/.25/.5/.75，概率 50%/20%/20%/10% | 1500 | 1200 | `train_bridge_mixed.py` |

共同默认：每卡 **BS4**、8 卡全局 **32**、累积 1、`log_every=1`、每 100 步保存、rank-125 LoRA、576×320、24 FPS。Stage 1 为 9600 条原视频切成 48000 段；Stage 2 为剩余 20997 条完整视频。5 个 held-out 验证样本由独立验证集提供。

每个训练脚本顶部可以修改 `GPU_IDS`、`GRAD_ACCUMULATION`、`STAGES` 等。默认执行顺序：

1. 自动补齐模型和 Stage 1 数据，已有校验文件不重下。
2. 单卡 BS4 前向/反向预检，然后多卡训练 Stage 1。
3. 重载最终权重，生成并核验 **5 条 Stage 1 validation**。
4. 仅在验证成功后删除 Stage 1 训练媒体，再下载 Stage 2。
5. 预检、训练 Stage 2，重载最终权重，再生成并核验 **5 条 Stage 2 validation**。

任一步失败就停止，不会继续下载/训练下一阶段。`AUTO_DOWNLOAD=false` 可使用自行准备好的完整数据。`SMOKE_TEST=false` 可跳过预检；默认保持开启。脚本不会自动把 BS4 降成 BS2。

`GPU_IDS="2,3"`、`GRAD_ACCUMULATION=4` 表示 2 卡 × 每卡 4 × 累积 4 = 全局 32。不调整累积而减少卡数时，全局 batch 会随之减小，训练步数不变。

### 存储空间与四版共用数据

默认每个脚本独立跑完两阶段，Stage 1 验证后删除媒体，Stage 2 媒体保留。默认 `DELETE_OTHER_STAGE_BEFORE_DOWNLOAD=true`：自动下载前清理当前不用的另一阶段训练媒体，避免同时存两套数据。此项只在 `AUTO_DOWNLOAD=true` 时生效。模型、权重、验证输入、prompt、划分清单不会被删除。

按默认设置依次运行四个完整训练脚本，会为下一版重新下载已删除的阶段。这节省空间，但增加下载时间。若要四版共享同一次阶段下载：

1. 四个训练脚本顶部均设 `STAGES="stage1"`、`DELETE_STAGE1_AFTER_TRAIN="false"`，依次运行四个脚本。
2. 四版 Stage 1 全部完成并验证后，把四个脚本的 `STAGES` 改为 `"stage2"`，再依次运行四个脚本。

只跑 Stage 2 时，会先核验本版本 Stage 1 的权重和验证结果，随后才清理 Stage 1 媒体。不要同时启动多个训练/下载脚本处理同一 `DATA_DIR`；内置文件锁会拒绝重叠任务，避免另一个任务清掉正在使用的数据。

### 权重和 SSH 断开

训练默认 `RUN_IN_TMUX=true`，自动创建 `fastrender-original`、`fastrender-s1000`、`fastrender-perceptual` 或 `fastrender-mixed` 后台会话；**断开 SSH 不影响后台训练**。系统需已安装 `tmux`。若设为 `false`，则在前台运行。

总日志在 `$WORK_DIR/logs/<版本>/run.log`；各阶段另有 `stage1-train.log`、`stage1-validation.log` 等。用 `tmux attach -t fastrender-perceptual` 可以回到对应会话，Ctrl-B 后按 D 离开；在会话内 Ctrl-C 会终止本任务及后续阶段。新服务器入口不启用旧服务器的“外部任务占卡即停止”守护。

各版只保留 `$OUTPUT_DIR/<版本>/ckpt/latest.safetensors`，Stage 2 读取本版 Stage 1 的最终权重并继续覆盖。`latest.json` 记录阶段、步数、完成标记和 SHA256，`training_config.json` 保存配置。验证分别保存在 `validation/stage1/`、`validation/stage2/`，每组含 5 条视频和 `cases.json`，附代理、首帧和目标视频的对比链接。

**LoRA 不含优化器状态，不支持精确断点续训。** 已有本版权重时，默认拒绝从 Stage 1 重训。要有意重训，将该脚本顶部的 `OVERWRITE_OUTPUT=true`，或者改用新的 `OUTPUT_DIR`。只跑 Stage 2 则必须已有完整的本版 Stage 1 权重，不能用中途权重或 Stage 2 权重替代。

## 5. 一个推理脚本生成视频

默认使用下载脚本准备的第一条验证样例以及本版本 `ckpt/latest.safetensors`，模型和权重就绪后可直接运行相应 inference 脚本。用自备输入时，仅修改该脚本顶部：

- `PROXY_VIDEO`：代理 MP4，158 帧、24 FPS。
- `FIRST_FRAME`：对应 RGB 首帧。
- `PROMPT`：描述文字；使用这一项时把 `PROMPT_FILE=""`。也可保持 `PROMPT_FILE` 指向 UTF-8 文本文件，非空时它优先。
- `LORA_PATH`：本版本权重；可以指向从旧服务器复制来的权重。
- `OUTPUT_VIDEO`：输出 MP4 路径。
- `GPU_ID`：推理物理卡号；`STEPS=1` 默认一步，也支持 2。

推理不需要训练视频或训练索引，也不加载 LPIPS 损失。四个推理脚本调用同一个生成器实现，只使用各自的 LoRA。每次推理会覆盖指定 `OUTPUT_VIDEO`，需要保留结果时修改文件名即可。
