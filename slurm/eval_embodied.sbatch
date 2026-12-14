#!/bin/bash
#SBATCH --job-name=eval-embodied
#SBATCH --time=04:00:00
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --output=outputs/slurm/%x-%j.out
# Evaluate one model on the embodied benchmarks with the smoke harness, for
# uncertainty-separation analysis (src/analyze_uq_separation.py).
#
#   MODEL=<HF dir or verl checkpoint dir> NAME=<label> sbatch --account=rrg-zhu2048 slurm/eval_embodied.sbatch [alfworld|eai|both]
#
# A verl FSDP checkpoint (a global_step_N dir containing actor/) is merged to a HF model first,
# into outputs/trust/hf/<NAME>. Same seed for every model, so all models see the same tasks.
# Env: EPISODES (ALFWorld, default 10, up to 15 decisions each), TASKS (EAI, default 50),
#      ALFWORLD_ARGS (default --force-continue)
source "${PROJECT_ROOT:-$SLURM_SUBMIT_DIR}/slurm/common.sh"

: "${MODEL:?set MODEL}" "${NAME:?set NAME}"
if [ -d "$MODEL/actor" ]; then
  HF="$ROOT/outputs/trust/hf/$NAME"
  if [ ! -f "$HF/config.json" ]; then
    echo "merging FSDP checkpoint $MODEL/actor -> $HF"
    (cd external/TRUST/third_party/verl_v0.6.1_checklist && \
      python -m verl.model_merger merge --backend fsdp --local_dir "$MODEL/actor" --target_dir "$HF")
  fi
  MODEL="$HF"
fi

# --force-continue: a decision (with UQ) at every ALFWorld step, not just until the first non-tool one
export MODEL OUT="$ROOT/outputs/eval/$NAME" EPISODES="${EPISODES:-10}" TASKS="${TASKS:-50}" \
  ALFWORLD_ARGS="${ALFWORLD_ARGS---force-continue}"
echo "evaluating $NAME: model=$MODEL out=$OUT episodes=$EPISODES tasks=$TASKS"
bash "$ROOT/slurm/smoke.sbatch" "${1:-both}"
