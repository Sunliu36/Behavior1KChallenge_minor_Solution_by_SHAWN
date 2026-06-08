#!/usr/bin/env bash
# Launch SFT training for pi05_b1k-6task_sft_gauss_lr2.5e-6_step20k
# Requirements: 2× GPU with ≥48 GiB each (e.g., A6000), upstream openpi-comet installed.
#
# Usage:
#   bash training/run_sft.sh                    # fresh start
#   bash training/run_sft.sh --resume           # resume from latest checkpoint
#
# Note: 20k steps × ~5s/step ≈ 28 hours. Each checkpoint is ~13 GB.

set -euo pipefail

OPENPI_ROOT="${OPENPI_ROOT:?Set OPENPI_ROOT to the upstream openpi-comet directory}"
LOG="${LOG:-/tmp/sft_pi05_pcd.log}"

cd "$OPENPI_ROOT"

CMD=(
    env
    WANDB_MODE=disabled
    XLA_PYTHON_CLIENT_ALLOCATOR=platform           # avoid BFC+orbax silent crash
    XLA_FLAGS="--xla_gpu_enable_triton_gemm=false"  # avoid ptxas SIGFAULT
    .venv/bin/python scripts/train.py
    pi05_b1k-6task_sft_gauss_lr2.5e-6_step20k
    "$@"
)

echo "Launching: ${CMD[*]}"
echo "Logs: $LOG"
nohup "${CMD[@]}" >> "$LOG" 2>&1 &
echo "Training PID: $!"
echo "Monitor:  tail -f $LOG"
