# FastRender3 · Wan2.2 Proxy → RGB Bridge

把引擎或程序生成的结构代理视频渲染成 RGB 视频。输入为**代理视频、prompt 和 RGB 首帧**，训练监督为逐帧对齐的 RGB 视频。模型以代理 latent 为起点，通过 Wan2.2-TI2V-5B 的 DiT 和 LoRA 预测 RGB 端点，再由 VAE 解码成视频。

默认推理进行 **1 次 DiT 前向**，起点时间标签为 **1000**，不额外加入随机噪声。两步模式用第一次预测与代理 latent 的中点再进行一次前向。训练尺寸为 **576×320**，输出视频为 **158 帧、24 FPS，约 6.58 秒**。

```text
代理视频 ── 冻结的 Wan VAE ── 代理 latent ──┐
RGB 首帧 ── 冻结的 Wan VAE ── 首帧 latent ──┼─ Wan DiT + LoRA ─ RGB latent ─ VAE 解码 ─ RGB 视频
prompt ──── 冻结的 UMT5 ───── 文本特征 ─────┘
RGB 真值 ── 冻结的 Wan VAE ── 训练时的端点监督
```

## 1. 环境

使用 Linux、Python 3.12 和支持 BF16 的 NVIDIA GPU。默认配置为单机 8 卡、每卡 batch 4，全局 batch 32。PyTorch 使用 CUDA 13.0 wheel，服务器驱动需支持相应版本。

修改 `launch/env/setup.sh` 顶部的 `PYTHON_BIN` 和 `ENV_DIR` 后执行：

```bash
bash launch/env/setup.sh
```

脚本创建独立虚拟环境，并按 `requirements.txt` 安装依赖。主要版本为 PyTorch `2.10.0+cu130`、TorchVision `0.25.0+cu130`、DiffSynth-Studio `2.2.3`、Transformers `5.18.0` 和 LPIPS `0.1.4`。普通 Python 包使用清华镜像，PyTorch wheel 使用上海交大镜像；固定版本的 DiffSynth 源码随仓库提供。

## 2. 模型与数据

所有启动脚本的顶部均可修改路径。默认位置如下，相关脚本中的路径应保持一致。

| 变量 | 内容 | 默认路径 |
| --- | --- | --- |
| `ENV_DIR` | Python 环境 | `.venv/` |
| `MODEL_DIR` | Wan DiT、VAE、UMT5 和 tokenizer | `model/Wan2.2-TI2V-5B/` |
| `DATA_DIR` | 数据总目录 | `data/` |
| `OUTPUT_DIR` | LoRA、验证和推理视频 | `output/` |
| `CACHE_DIR` | 模型及依赖缓存 | `cache/` |
| `WORK_DIR` | 配置、日志和临时文件的根目录 | 仓库目录 |

修改 `launch/download/download.sh` 顶部路径后执行：

```bash
bash launch/download/download.sh
```

模型从 ModelScope 的 `Wan-AI/Wan2.2-TI2V-5B` 下载。数据使用 SolarRenderer-Data 的 Magpie 子集，从 `hf-mirror.com` 下载，固定版本为 `607df0191a6b928694a4abb226e262a279105f3b`。感知损失使用的 VGG16 也由该脚本下载。

默认 `DATA_STAGE="stage1"`，准备第一阶段训练数据、prompt 索引和 5 组验证输入。可改为 `stage2` 下载第二阶段，或改为 `both` 同时保存两阶段。已下载且通过校验的文件会复用。

每条训练样本包含四个同名文件：

```text
sample.condition.mp4    代理视频
sample.render.mp4       配对的 RGB 视频
sample.first_frame.png  RGB 首帧
sample.json             文字标注
```

代理和 RGB 视频应具有相同的相机、时间轴与运动；首帧图像应与 RGB 视频第一帧对齐。

## 3. 两阶段训练

训练集按原视频 ID 和固定随机种子划分，同一条视频的切片只属于一个阶段。

| 配置 | Stage 1：短片训练 | Stage 2：全片训练 |
| --- | --- | --- |
| 原视频数 | 9,600 | 20,997 |
| 训练样本 | 每条切成 5 段，共 48,000 段 | 20,997 条完整视频 |
| 真实帧 / VAE 输入帧 | 31 或 32 / 33 | 158 / 161 |
| 默认优化器步数 | 1,500 | 1,200 |
| 初始权重 | 原始 Wan2.2 + 新建 LoRA | 原始 Wan2.2 + Stage 1 LoRA |

两个阶段均冻结 VAE、UMT5 和 DiT 原始权重，只训练 rank-125 LoRA。优化器为 AdamW，学习率 `1e-4`，weight decay `0.01`，梯度裁剪 `1.0`。

原版每次训练以 75% 概率从纯代理 latent 开始，以 25% 概率从代理和 RGB 真值 latent 的中点开始。中点样本带有微小随机扰动，`bridge_sigma=0.005`；纯代理样本不加噪。模型预测 RGB 端点，使用 latent MSE 监督。

修改训练脚本顶部的路径和 GPU 设置后执行：

```bash
bash launch/train/original.sh
```

默认 `STAGES="stage1 stage2"`，依次完成两个阶段。每个阶段结束后重新加载最终 LoRA，生成 5 条完整验证视频。Stage 1 验证成功后删除其训练媒体，再下载并训练 Stage 2。设置 `DELETE_STAGE1_AFTER_TRAIN="false"` 可保留第一阶段数据。

使用较少 GPU 时，修改 `GPU_IDS` 和 `GRAD_ACCUMULATION`。例如 `GPU_IDS="0,1"`、`GRAD_ACCUMULATION=4` 对应 2 卡 × 每卡 4 × 累积 4，全局 batch 仍为 32。

训练每步记录 loss，每 100 步及结束时覆盖本版本的 `ckpt/latest.safetensors`。Stage 2 载入本版 Stage 1 最终 LoRA，并继续覆盖同一份权重。LoRA 文件不包含优化器状态；重新执行完整训练不会从中断步数继续。已有权重时，重新训练需在脚本中设置 `OVERWRITE_OUTPUT="true"`。

## 4. 三个实验版本

三个版本分别调整第一阶段步数、训练损失和 bridge 采样位置，使用相同的生成器与推理流程。

| 版本 | 调整内容 | Stage 1 / Stage 2 步数 | 启动命令 |
| --- | --- | --- | --- |
| `s1000` | 仅将第一阶段缩短为 1000 步，其余设置与原版一致 | 1000 / 1200 | `bash launch/train/s1000.sh` |
| `perceptual` | 在 latent MSE 上增加 LPIPS 和图像梯度损失 | 1500 / 1200 | `bash launch/train/perceptual.sh` |
| `mixed` | 使用四个 bridge 位置进行训练 | 1500 / 1200 | `bash launch/train/mixed.sh` |

感知损失版使用：

```text
L = L_latent + 0.1 × (L_LPIPS + L_grad)
```

每条视频抽取最多 4 张非首帧，解码后与原始 RGB 真值比较。LPIPS 使用冻结的 VGG 特征，梯度损失比较横向和纵向相邻像素差分。两项损失通过 VAE 解码传回 LoRA，只在训练时计算。

混合时间版的采样分布为：

| progress | 概率 | 输入位置 | timestep |
| --- | --- | --- | --- |
| 0 | 50% | 纯代理 latent | 1000 |
| 0.25 | 20% | 75% 代理 + 25% RGB 真值 | 750 |
| 0.5 | 20% | 50% 代理 + 50% RGB 真值 | 500 |
| 0.75 | 10% | 25% 代理 + 75% RGB 真值 | 250 |

非零 progress 保留与原版相同的微小随机扰动。RGB 真值仅用于训练时构造混合输入；推理仍从纯代理 latent 开始。

四个版本共用下载的数据。若要先完成所有版本的 Stage 1 再切换 Stage 2，将各训练脚本设为 `STAGES="stage1"`、`DELETE_STAGE1_AFTER_TRAIN="false"` 并依次运行；全部完成后改为 `STAGES="stage2"`，再依次运行。

## 5. 推理与输出

修改对应推理脚本顶部的输入、权重和输出路径后执行：

```bash
bash launch/inference/original.sh
```

另外三个版本分别使用 `launch/inference/s1000.sh`、`launch/inference/perceptual.sh` 和 `launch/inference/mixed.sh`。

| 参数 | 内容 |
| --- | --- |
| `PROXY_VIDEO` | 158 帧、24 FPS 的代理视频 |
| `FIRST_FRAME` | 对齐的 RGB 首帧 |
| `PROMPT` | 视频描述 |
| `PROMPT_FILE` | 描述文本文件，非空时优先于 `PROMPT` |
| `LORA_PATH` | 对应版本的 LoRA 权重 |
| `OUTPUT_VIDEO` | 输出 MP4 路径 |
| `GPU_ID` | 推理使用的 GPU |
| `STEPS` | DiT 前向次数，支持 1 或 2 |

默认使用下载脚本准备的第一组验证输入。直接填写 `PROMPT` 时，将 `PROMPT_FILE` 设为 `""`。推理只需要模型、LoRA、代理视频、RGB 首帧和描述文本。

各版本的输出相互独立：

```text
output/<版本>/
├── ckpt/
│   ├── latest.safetensors
│   ├── latest.json
│   └── training_config.json
├── validation/
│   ├── stage1/
│   └── stage2/
└── inference/
    └── result.mp4
```

每个验证目录包含 5 条生成视频和 `cases.json`，并提供对应代理、首帧和 RGB 真值的链接。`latest.json` 记录权重所属阶段、训练步数和完成状态。
