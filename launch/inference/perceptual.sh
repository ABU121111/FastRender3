#!/usr/bin/env bash
# perceptual 版推理。四版生成器结构相同，使用各自训练出的 LoRA。
# ===== 只需修改这里；可直接填写绝对路径，支持空格 =====
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)" # 解压后的代码目录，通常无需改
WORK_DIR="$REPO_DIR"                         # 配置、日志和临时文件所在目录
ENV_DIR="$WORK_DIR/.venv"                    # Python 3.12 虚拟环境
MODEL_DIR="$WORK_DIR/model/Wan2.2-TI2V-5B"   # Wan 模型目录
DATA_DIR="$WORK_DIR/data"                    # 下面自动创建 FastRender/ 等子目录
OUTPUT_DIR="$WORK_DIR/output"                # 各版权重、validation、推理视频
CACHE_DIR="$WORK_DIR/cache"                  # 所有下载及模型缓存

GPU_ID="0"
INPUT_DIR="$DATA_DIR/FastRender/validation/magpie/scene09_player1_029250"
PROXY_VIDEO="$INPUT_DIR/condition.mp4"       # 158 帧、24 FPS 的代理视频
FIRST_FRAME="$INPUT_DIR/first_frame.png"     # 对应的 RGB 首帧
PROMPT=""                                  # 自备输入时可直接在引号内填写描述
PROMPT_FILE="$INPUT_DIR/prompt.txt"          # 非空时优先读取此文件；使用上面的 PROMPT 时改为 ""
LORA_PATH="$OUTPUT_DIR/perceptual/ckpt/latest.safetensors"
OUTPUT_VIDEO="$OUTPUT_DIR/perceptual/inference/result.mp4"
PROXY_TYPE="graybox"                        # 本数据默认 graybox
STEPS=1                                    # 默认一步推理；支持 1 或 2
# 默认用下载脚本准备的第一条验证输入；无需训练数据，只需模型、LoRA 和输入文件。
# ===== 下方无需修改 =====
set -euo pipefail
if [[ ! -x "$ENV_DIR/bin/python" ]]; then
  echo "环境不存在：$ENV_DIR；请先修改并运行 launch/env/setup.sh，确保各脚本 ENV_DIR 相同。" >&2
  exit 1
fi
exec "$ENV_DIR/bin/python" "$REPO_DIR/launch/runner.py" \
  --repo "$REPO_DIR" --work "$WORK_DIR" --env "$ENV_DIR" \
  --model "$MODEL_DIR" --data "$DATA_DIR" --output "$OUTPUT_DIR" --cache "$CACHE_DIR" \
  inference --variant perceptual --gpus "$GPU_ID" --proxy "$PROXY_VIDEO" --reference "$FIRST_FRAME" \
  --prompt "$PROMPT" --prompt-file "$PROMPT_FILE" --lora "$LORA_PATH" \
  --video-output "$OUTPUT_VIDEO" --proxy-type "$PROXY_TYPE" --steps "$STEPS"

