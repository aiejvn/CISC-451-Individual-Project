#!/bin/bash
#SBATCH --job-name=trust-reshard
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=160G
#SBATCH --output=outputs/slurm/%x-%j.out
# CPU job: reshard the latest TRUST checkpoint from 8 to 4 FSDP ranks (adds ~88 GB next to it).
# Peak memory is about one full copy of the Adam state (~64 GB) plus page cache.
source "${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}/resume/env.sh"
CKPT="${CKPT_DIR:-$ROOT/outputs/trust/checkpoints/v3_grpo_6/v3_agent_uq/train-cm2-aug-balanced-no-neg_6}"
step="${STEP:-$(cat "$CKPT/latest_checkpointed_iteration.txt")}"
python -u "$ROOT/resume/reshard_fsdp.py" "$CKPT/global_step_$step/actor" --to "${TO:-4}"
bash "$ROOT/slurm/archive_logs.sh" "$SLURM_JOB_ID" >/dev/null 2>&1 || true
