#!/usr/bin/env bash
# Launch evaluation on a single task: spin up the policy server, run OmniGibson eval client.
#
# Usage:
#   bash evaluation/run_eval.sh <TASK_NAME> <INSTANCE_IDS> [GPU] [WITH_VIDEO]
# Example:
#   bash evaluation/run_eval.sh picking_up_trash '[0,1,2]' 0 false
#   bash evaluation/run_eval.sh sorting_household_items '[0,1,2,3,4,5,6,7,8,9]' 1 true

set -euo pipefail

TASK="${1:?task name required}"
IDS="${2:-[0,1,2]}"
GPU="${3:-0}"
WITH_VIDEO="${4:-false}"

# ── Required environment paths ──
OPENPI_ROOT="${OPENPI_ROOT:?Set OPENPI_ROOT to upstream openpi-comet directory}"
B1K_ROOT="${B1K_ROOT:?Set B1K_ROOT to BEHAVIOR-1K/OmniGibson directory}"
OMNIGIBSON_DATA="${OMNIGIBSON_DATA:?Set OMNIGIBSON_DATA to your omnigibson_data path}"
CKPT_DIR="${CKPT_DIR:?Set CKPT_DIR to your SFT checkpoint dir (e.g. /path/to/openpi/10000)}"
BEHAVIOR_PYTHON="${BEHAVIOR_PYTHON:?Set BEHAVIOR_PYTHON to OmniGibson conda env python}"
LIBSTDCPP="${LIBSTDCPP:?Set LIBSTDCPP to libstdc++.so.6 path (the one OmniGibson env uses)}"

SFT_CONFIG="${SFT_CONFIG:-pi05_b1k-6task_sft_gauss_lr2.5e-6_step20k}"
OUTDIR="${OUTDIR:-./outputs/eval_${TASK}}"
PORT=$((8000 + GPU))
APPDATA="/tmp/appdata_${TASK}_g${GPU}"
SERVER_LOG="/tmp/srv_${TASK}_g${GPU}.log"
EVAL_LOG="/tmp/eval_${TASK}_g${GPU}.log"

# Optional: task-correlated noise (gaussian if empty)
CHOLESKY_DIR="${CHOLESKY_DIR:-${OPENPI_ROOT}/assets}"
CHOLESKY="${CHOLESKY_DIR}/action_correlation_cholesky_${TASK}.npy"
NOISE_ARG=""
if [[ "${USE_TASK_CORR:-false}" == "true" ]] && [[ -f "$CHOLESKY" ]]; then
    NOISE_ARG="--correlated_noise_path=$CHOLESKY"
fi

echo "── Eval setup ──"
echo "  Task:        $TASK"
echo "  Instances:   $IDS"
echo "  GPU:         $GPU (port $PORT)"
echo "  With video:  $WITH_VIDEO"
echo "  Output:      $OUTDIR"
echo "  CKPT:        $CKPT_DIR"
echo "  Noise:       ${NOISE_ARG:-gaussian (default)}"

fuser -k ${PORT}/tcp 2>/dev/null || true
sleep 2

# ── 1. Start policy server ──
cd "$OPENPI_ROOT"
CUDA_VISIBLE_DEVICES=$GPU XLA_FLAGS="--xla_gpu_autotune_level=0" \
.venv/bin/python scripts/serve_b1k.py \
    --task_name="$TASK" --control_mode=receeding_horizon --max_len=32 --port=$PORT \
    $NOISE_ARG \
    policy:checkpoint --policy.config="$SFT_CONFIG" --policy.dir="$CKPT_DIR" \
    > "$SERVER_LOG" 2>&1 &
SERVER_PID=$!
echo "Server PID: $SERVER_PID (log: $SERVER_LOG)"

# Wait for server ready
TIMEOUT=600; START=$(date +%s)
while true; do
    sleep 5
    grep -q "server listening on" "$SERVER_LOG" 2>/dev/null && break
    if ! kill -0 $SERVER_PID 2>/dev/null; then
        echo "ERROR: server died"; tail -10 "$SERVER_LOG"; exit 1
    fi
    if [ $(($(date +%s)-START)) -gt $TIMEOUT ]; then
        echo "TIMEOUT waiting for server"; kill $SERVER_PID; exit 1
    fi
done
echo "Server ready."

# ── 2. Run OmniGibson eval client ──
mkdir -p "$OUTDIR"
CUDA_VISIBLE_DEVICES=$GPU \
LD_PRELOAD="$LIBSTDCPP" \
OMNI_KIT_ACCEPT_EULA=YES \
OMNIGIBSON_DATA_PATH="$OMNIGIBSON_DATA" \
OMNIGIBSON_APPDATA_PATH="$APPDATA" \
"$BEHAVIOR_PYTHON" "$B1K_ROOT/omnigibson/learning/eval.py" \
    policy=websocket "task.name=$TASK" "log_path=$OUTDIR" \
    "eval_instance_ids=$IDS" write_video=$WITH_VIDEO \
    "++model.port=$PORT" \
    > "$EVAL_LOG" 2>&1
EC=$?

kill $SERVER_PID 2>/dev/null || true
sleep 3

echo "── Done (exit=$EC) ──"
echo "Metrics: $OUTDIR/metrics/"
[[ "$WITH_VIDEO" == "true" ]] && echo "Videos:  $OUTDIR/videos/"

# Print summary
python3 - <<PY
import json, glob, os
fs = sorted(glob.glob('$OUTDIR/metrics/*.json'))
if not fs:
    print('No metrics produced.'); exit()
print(f'\n{"file":<50} {"Q":<6} {"steps":<8} {"norm_time":<10}')
qs = []
for f in fs:
    d = json.load(open(f))
    q = d.get('q_score', {}).get('final', d.get('q_score'))
    nt = d.get('time', {}).get('normalized_time', '?')
    st = d.get('time', {}).get('simulator_steps', '?')
    if isinstance(q, (int, float)): qs.append(float(q))
    nt_s = f'{nt:.3f}' if isinstance(nt, (int, float)) else nt
    print(f'{os.path.basename(f):<50} {q!s:<6} {st!s:<8} {nt_s}')
if qs:
    print(f'\nAVG Q over {len(qs)} trial(s) = {sum(qs)/len(qs):.4f}')
PY
