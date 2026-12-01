#!/usr/bin/env bash
# 混合时间版：progress 0/.25/.5/.75，概率 .5/.2/.2/.1；1500 / 1200 步
# ===== 只需修改这里；与下载脚本保持相同模型、数据和环境路径 =====
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)" # 解压后的代码目录，通常无需改
WORK_DIR="$REPO_DIR"                         # 配置、日志和临时文件所在目录
ENV_DIR="$WORK_DIR/.venv"                    # Python 3.12 虚拟环境
MODEL_DIR="$WORK_DIR/model/Wan2.2-TI2V-5B"   # Wan 模型目录
DATA_DIR="$WORK_DIR/data"                    # 下面自动创建 FastRender/ 等子目录
OUTPUT_DIR="$WORK_DIR/output"                # 各版权重、validation、推理视频
CACHE_DIR="$WORK_DIR/cache"                  # 所有下载及模型缓存

GPU_IDS="0,1,2,3,4,5,6,7"          # 使用的物理卡号；每卡 BS 固定为 4
GRAD_ACCUMULATION=1                # 全局 BS = 卡数 × 4 × 此值
STAGES="stage1 stage2"              # 默认一条命令跑完两阶段；也可只填 stage1 或 stage2
AUTO_DOWNLOAD="true"               # 自动补齐模型/本阶段数据；已有校验文件不重下
MODEL_WORKERS=6
DATA_WORKERS=32
DELETE_STAGE1_AFTER_TRAIN="true"    # Stage 1 及 5 条验证全部成功后删除其训练媒体
DELETE_STAGE2_AFTER_TRAIN="false"   # Stage 2 验证成功后是否删除其训练媒体
DELETE_OTHER_STAGE_BEFORE_DOWNLOAD="true" # 自动下载前清理当前不用的另一阶段媒体
SMOKE_TEST="true"                  # 各阶段先做单卡 BS4 前向/反向预检；不修改正式权重
OVERWRITE_OUTPUT="false"           # 已有本版权重时拒绝重训；有意重训才改 true
RUN_IN_TMUX="true"                 # 自动创建后台会话，SSH 断开继续；需系统已安装 tmux
# 保存：每 100 步及结束时覆盖本版 ckpt/latest.safetensors；log_every=1。
# 各阶段结束自动重载最终权重，分别生成 5 条 validation。
# 分阶段跑四版以复用数据：先把四个脚本 STAGES 改 stage1、DELETE_STAGE1_AFTER_TRAIN 改 false；
# 四版 Stage 1 全完成后，再把 STAGES 改 stage2，依次运行。不要同时启动多个训练脚本。
# ===== 下方无需修改；版本已固定，不需终端传参或 export =====
set -euo pipefail
if [[ ! -x "$ENV_DIR/bin/python" ]]; then
  echo "环境不存在：$ENV_DIR；请先修改并运行 launch/env/setup.sh，确保各脚本 ENV_DIR 相同。" >&2
  exit 1
fi
exec "$ENV_DIR/bin/python" "$REPO_DIR/launch/runner.py" \
  --repo "$REPO_DIR" --work "$WORK_DIR" --env "$ENV_DIR" \
  --model "$MODEL_DIR" --data "$DATA_DIR" --output "$OUTPUT_DIR" --cache "$CACHE_DIR" \
  train --variant mixed --gpus "$GPU_IDS" --accumulation "$GRAD_ACCUMULATION" \
  --stages "$STAGES" --auto-download "$AUTO_DOWNLOAD" \
  --model-workers "$MODEL_WORKERS" --data-workers "$DATA_WORKERS" \
  --delete-stage1 "$DELETE_STAGE1_AFTER_TRAIN" --delete-stage2 "$DELETE_STAGE2_AFTER_TRAIN" \
  --delete-other-stage "$DELETE_OTHER_STAGE_BEFORE_DOWNLOAD" --smoke-test "$SMOKE_TEST" \
  --overwrite-output "$OVERWRITE_OUTPUT" --tmux "$RUN_IN_TMUX"

