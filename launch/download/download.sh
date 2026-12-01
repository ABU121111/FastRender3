#!/usr/bin/env bash
# ===== 只需修改这里；与环境/训练脚本保持相同路径 =====
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)" # 解压后的代码目录，通常无需改
WORK_DIR="$REPO_DIR"                         # 配置、日志和临时文件所在目录
ENV_DIR="$WORK_DIR/.venv"                    # Python 3.12 虚拟环境
MODEL_DIR="$WORK_DIR/model/Wan2.2-TI2V-5B"   # Wan 模型目录
DATA_DIR="$WORK_DIR/data"                    # 下面自动创建 FastRender/ 等子目录
OUTPUT_DIR="$WORK_DIR/output"                # 各版权重、validation、推理视频
CACHE_DIR="$WORK_DIR/cache"                  # 所有下载及模型缓存

DATA_STAGE="stage1"                # stage1 / stage2 / both / none（none 只准备公共索引/验证输入）
DOWNLOAD_MODEL="true"              # Wan、VAE、UMT5、tokenizer；ModelScope 下载
DOWNLOAD_LPIPS="true"              # 感知版的 VGG16；国内 hf-mirror 下载
MODEL_WORKERS=6
DATA_WORKERS=32
DELETE_OTHER_STAGE="false"         # true：只下单阶段前删除另一阶段的训练媒体
# 已存在且校验通过的文件自动复用。both 会同时保存两阶段，请确认空间足够。
# ===== 下方无需修改。所有环境变量由程序内部设置 =====
set -euo pipefail
if [[ ! -x "$ENV_DIR/bin/python" ]]; then
  echo "环境不存在：$ENV_DIR；请先修改并运行 launch/env/setup.sh，确保各脚本 ENV_DIR 相同。" >&2
  exit 1
fi
exec "$ENV_DIR/bin/python" "$REPO_DIR/launch/runner.py" \
  --repo "$REPO_DIR" --work "$WORK_DIR" --env "$ENV_DIR" \
  --model "$MODEL_DIR" --data "$DATA_DIR" --output "$OUTPUT_DIR" --cache "$CACHE_DIR" \
  download --data-stage "$DATA_STAGE" --download-model "$DOWNLOAD_MODEL" \
  --download-lpips "$DOWNLOAD_LPIPS" --delete-other-stage "$DELETE_OTHER_STAGE" \
  --model-workers "$MODEL_WORKERS" --data-workers "$DATA_WORKERS"

