#!/usr/bin/env bash
# ===== 只需修改这里：所有路径可用绝对路径，支持空格 =====
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)" # 解压后的代码目录，通常无需改
WORK_DIR="$REPO_DIR"                         # 配置、日志和临时文件所在目录
ENV_DIR="$WORK_DIR/.venv"                    # Python 3.12 虚拟环境
MODEL_DIR="$WORK_DIR/model/Wan2.2-TI2V-5B"   # Wan 模型目录
DATA_DIR="$WORK_DIR/data"                    # 下面自动创建 FastRender/ 等子目录
OUTPUT_DIR="$WORK_DIR/output"                # 各版权重、validation、推理视频
CACHE_DIR="$WORK_DIR/cache"                  # 所有下载及模型缓存
PYTHON_BIN="python3.12"                     # 已安装的 Python 3.12，也可填绝对路径
# ===== 下方通常无需修改。创建环境并从国内镜像安装固定版本依赖 =====
set -euo pipefail
command -v "$PYTHON_BIN" >/dev/null || { echo "请把 PYTHON_BIN 改成已安装的 Python 3.12 路径。" >&2; exit 1; }
exec "$PYTHON_BIN" "$REPO_DIR/launch/runner.py" \
  --repo "$REPO_DIR" --work "$WORK_DIR" --env "$ENV_DIR" \
  --model "$MODEL_DIR" --data "$DATA_DIR" --output "$OUTPUT_DIR" --cache "$CACHE_DIR" \
  setup

