#!/bin/bash
# Round-1 embodied eval on the freed GPU: base Qwen3-4B-Instruct-2507 vs main-run step 200, then resume training.
set -u
ROOT=/root/CISC-451-Individual-Project; cd "$ROOT"
CK=$ROOT/outputs/trust/checkpoints/1gpu/v3_agent_uq/1gpu-main-local231755
OUTB=/root/eval_runs/round1
PROMPTS=/root/eval_runs/prep/eai/virtualhome/generate_prompts/action_sequencing/helm_prompt.json
export ALFWORLD_DATA=$ROOT/rorqual-migration/data/alfworld HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
log() { echo "[$(date '+%T')] $*"; }
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
if kill -0 231755 2>/dev/null || [ "$used" -gt 4000 ]; then log "training still on the GPU (${used} MiB used); not starting eval"; exit 1; fi

pids=()
run() {  # name model
  local out=$OUTB/$1; mkdir -p "$out"
  .venv-eval/bin/python src/smoke_trust_embodied.py alfworld --model "$2" --episodes 10 --force-continue --out "$out" > "$out/alfworld.log" 2>&1 & pids+=($!)
  .venv-eval/bin/python src/smoke_trust_embodied.py eai --model "$2" --tasks 50 --eai-prompts "$PROMPTS" --out "$out" > "$out/eai.log" 2>&1 & pids+=($!)
  log "started $1 ($2)"
}

run base /dev/shm/models/Qwen3-4B-Instruct-2507
log "merging step 200"
(cd external/TRUST/third_party/verl_v0.6.1_checklist && OMP_NUM_THREADS=4 "$ROOT/.venv-trust/bin/python" -m verl.model_merger merge \
   --backend fsdp --local_dir "$CK/global_step_200/actor" --target_dir /dev/shm/eval_models/main-step200) > "$OUTB/merge.log" 2>&1 \
  || { log "merge failed"; tail "$OUTB/merge.log"; }
run step200 /dev/shm/eval_models/main-step200

fail=0
for p in "${pids[@]}"; do wait "$p" || fail=1; done
log "generation done (fail=$fail)"; nvidia-smi --query-gpu=memory.used --format=csv,noheader

spids=()
for n in base step200; do
  (cd "$OUTB/$n" && timeout 3600 "$ROOT/.venv-eai/bin/eai-eval" --dataset virtualhome --eval-type action_sequencing --mode evaluate_results \
     --llm-response-path "$OUTB/$n/eai_responses" --output-dir "$OUTB/$n/eai_eval" --num-workers 6 > "$OUTB/$n/eai_score.log" 2>&1) & spids+=($!)
done
# resume training while EAI scoring (CPU only) runs
echo -n 200 > "$CK/latest_checkpointed_iteration.txt"
log "tracker -> $(cat "$CK/latest_checkpointed_iteration.txt"); relaunching training"
( PROJECT_ROOT=$ROOT JUDGE_MODEL=/dev/shm/models/Qwen3-30B-A3B-Instruct-2507-FP8 POLICY_MODEL=/dev/shm/models/Qwen3-4B-Instruct-2507 \
  JUDGE_WAIT_MIN=40 RUN_TAG=main-r200 setsid nohup bash resume/train_1gpu.sbatch TOTAL_EPOCHS=1 SAVE_FREQ=25 TEST_FREQ=576 \
  ROLLOUT_N=8 MAX_RESPONSE_LENGTH=2048 ROLLOUT_MAX_NUM_SEQS=128 CHECK_MAX_TOKENS=512 EXPERIMENT_NAME=1gpu-main-local231755 \
  > /workspace/cisc451/main_launcher_r200.log 2>&1 < /dev/null & )
sleep 5; log "launcher: $(pgrep -f 'train_1gpu' | head -3 | tr '\n' ' ')"
wait "${spids[@]}"
log "EAI scoring done"
mkdir -p "$ROOT/outputs/eval" && cp -r "$OUTB" "$ROOT/outputs/eval/" && log "copied to outputs/eval/round1"
