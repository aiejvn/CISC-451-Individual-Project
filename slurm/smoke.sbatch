#!/bin/bash
#SBATCH --job-name=trust-smoke
#SBATCH --time=01:00:00
#SBATCH --gpus=nvidia_h100_80gb_hbm3_3g.40gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=outputs/slurm/%x-%j.out
# Smoke run of TRUST's decision protocol on ALFWorld and/or EAI VirtualHome
# (src/smoke_trust_embodied.py). Prefer: bash slurm/submit.sh smoke [alfworld|eai|both]
#
# Env: MODEL     HF id in the offline cache or a local path (default Qwen/Qwen3-1.7B)
#      EPISODES  ALFWorld episodes (3)     TASKS  EAI tasks (10)
#      OUT       output dir (outputs/smoke/<jobid>)   ALFWORLD_ARGS  extra harness flags, e.g. --force-continue
source "${PROJECT_ROOT:-$SLURM_SUBMIT_DIR}/slurm/common.sh"

BENCH="${1:-both}"
MODEL="${MODEL:-Qwen/Qwen3-1.7B}"
OUT="${OUT:-$ROOT/outputs/smoke/${SLURM_JOB_ID:-local}}"
mkdir -p "$OUT"
echo "bench=$BENCH model=$MODEL out=$OUT"

if [[ "$BENCH" == alfworld || "$BENCH" == both ]]; then
  # shellcheck disable=SC2086
  python src/smoke_trust_embodied.py alfworld --model "$MODEL" --episodes "${EPISODES:-3}" --out "$OUT" ${ALFWORLD_ARGS:-}
fi

if [[ "$BENCH" == eai || "$BENCH" == both ]]; then
  EAI=(--dataset virtualhome --eval-type action_sequencing)
  PROMPTS="$OUT/eai/virtualhome/generate_prompts/action_sequencing/helm_prompt.json"
  # eai-eval lives in its own py3.8 venv
  # eai-eval writes a logs/ dir into its cwd, so run it from $OUT
  [ -f "$PROMPTS" ] || (cd "$OUT" && "$ROOT/.venv-eai/bin/eai-eval" "${EAI[@]}" --mode generate_prompts --output-dir "$OUT/eai")
  python src/smoke_trust_embodied.py eai --model "$MODEL" --tasks "${TASKS:-10}" --eai-prompts "$PROMPTS" --out "$OUT"
  (cd "$OUT" && "$ROOT/.venv-eai/bin/eai-eval" "${EAI[@]}" --mode evaluate_results \
    --llm-response-path "$OUT/eai_responses" --output-dir "$OUT/eai_eval" --num-workers "${SLURM_CPUS_PER_TASK:-4}")
fi

echo "[$(date '+%F %T')] done -> $OUT"
