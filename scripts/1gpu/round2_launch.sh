#!/bin/bash
# Round 2 = final eval + RQ2 (UQ-signal comparison), then the anti-padding branch (user, 2026-12-18).
#   1. wait for the main run (launcher pid $MAIN_PID) to exit; check the step-563 checkpoint; merge it to HF
#   2. eval base / step 375 / step 563 on the free GPU: ALFWorld valid_unseen 60 games (2 shards) and
#      EAI VirtualHome 200 tasks, seed 0, --force-continue, --uq-samples 10, --verbalized
#   3. eai-eval scoring, per-task success join, shard merge, UQ analysis (both labels)
#   4. launch outputs/runs/launch/branch375_trunc.sh (needs the whole GPU, so only after 2)
set -u
ROOT=/root/CISC-451-Individual-Project; cd "$ROOT"
MAIN_PID="${MAIN_PID:?launcher pid of the main run}"
CK=$ROOT/outputs/trust/checkpoints/1gpu/v3_agent_uq/1gpu-main-local231755
OUT=$ROOT/outputs/eval/round2; WORK=/root/eval_runs/round2
PROMPTS=/root/eval_runs/prep/eai/virtualhome/generate_prompts/action_sequencing/helm_prompt.json
ALF_EPISODES=${ALF_EPISODES:-60}; EAI_TASKS=${EAI_TASKS:-200}; K=${K:-10}; ALF_SHARDS=${ALF_SHARDS:-2}
export ALFWORLD_DATA=$ROOT/rorqual-migration/data/alfworld HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
log() { echo "[$(date '+%F %T')] $*"; }
mkdir -p "$WORK" "$OUT"

# 1. wait for the main run, then the final checkpoint
while kill -0 "$MAIN_PID" 2>/dev/null; do sleep 60; done
log "main run exited: $(tail -1 /workspace/cisc451/main_launcher_r200b.log)"
# The tracker lags one save behind (it is finalized at the next save), so take the newest step dir
# whose async write finished instead of trusting latest_checkpointed_iteration.txt.
FINAL=$(ls -d "$CK"/global_step_* | sed 's/.*global_step_//' | sort -n | while read s; do
          [ -f "$CK/global_step_$s/actor/.async_done_rank_0_of_1" ] && echo "$s"; done | tail -1)
log "tracker=$(cat "$CK/latest_checkpointed_iteration.txt"), newest complete checkpoint=$FINAL"
[ -n "$FINAL" ] || { log "no complete checkpoint; stop"; exit 1; }
[ -f "$CK/global_step_$FINAL/actor/.async_done_rank_0_of_1" ] || { log "step $FINAL checkpoint incomplete; stop"; exit 1; }
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
[ "$used" -lt 4000 ] || { log "GPU still in use (${used} MiB); stop"; exit 1; }
if [ ! -f "$ROOT/outputs/trust/hf/main-step$FINAL/config.json" ]; then
  (cd external/TRUST/third_party/verl_v0.6.1_checklist && OMP_NUM_THREADS=4 "$ROOT/.venv-trust/bin/python" -m verl.model_merger merge \
     --backend fsdp --local_dir "$CK/global_step_$FINAL/actor" --target_dir "$ROOT/outputs/trust/hf/main-step$FINAL") > "$WORK/merge.log" 2>&1 \
    || { log "merge failed"; tail "$WORK/merge.log"; exit 1; }
fi
mkdir -p /dev/shm/eval_models
for m in main-step375 "main-step$FINAL"; do cp -rn "$ROOT/outputs/trust/hf/$m" /dev/shm/eval_models/; done
declare -A MODELS=([base]=/dev/shm/models/Qwen3-4B-Instruct-2507 [step375]=/dev/shm/eval_models/main-step375 \
                   ["step$FINAL"]=/dev/shm/eval_models/main-step$FINAL)
log "models: ${!MODELS[*]}"

# 2. eval: per model, ALF_SHARDS ALFWorld shards + 1 EAI process, all on the GPU at once
COMMON=(--uq-samples "$K" --verbalized --seed 0)
pids=()
for name in "${!MODELS[@]}"; do
  m=${MODELS[$name]}
  for sh in $(seq 0 $((ALF_SHARDS - 1))); do
    d=$WORK/$name/alfworld_shard$sh; mkdir -p "$d"
    .venv-eval/bin/python src/smoke_trust_embodied.py alfworld --model "$m" --episodes "$ALF_EPISODES" --force-continue \
      --shard "$sh" --num-shards "$ALF_SHARDS" "${COMMON[@]}" --out "$d" > "$d/run.log" 2>&1 & pids+=($!)
  done
  d=$WORK/$name/eai; mkdir -p "$d"
  .venv-eval/bin/python src/smoke_trust_embodied.py eai --model "$m" --tasks "$EAI_TASKS" --eai-prompts "$PROMPTS" \
    "${COMMON[@]}" --out "$d" > "$d/run.log" 2>&1 & pids+=($!)
done
log "started ${#pids[@]} eval processes"
fail=0; for p in "${pids[@]}"; do wait "$p" || fail=1; done
log "eval generation done (fail=$fail)"

# 3. score EAI, merge shards into one dir per model, analyse
for name in "${!MODELS[@]}"; do
  d=$WORK/$name/eai
  (cd "$d" && timeout 3600 "$ROOT/.venv-eai/bin/eai-eval" --dataset virtualhome --eval-type action_sequencing --mode evaluate_results \
     --llm-response-path "$d/eai_responses" --output-dir "$d/eai_eval" --num-workers 4 > "$d/eai_score.log" 2>&1)
  python3 src/join_eai_success.py "$d"
  python3 - "$WORK/$name" "$OUT/$name" "$ALF_SHARDS" <<'EOF'
import json, shutil, sys
from pathlib import Path
src, dst, n = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
dst.mkdir(parents=True, exist_ok=True)
for kind in ("decisions", "episodes"):
    out = []
    for sh in range(n):
        for f in sorted((src / f"alfworld_shard{sh}").glob(f"alfworld_*_{kind}.jsonl")):
            stem = f.name
            for line in open(f):
                r = json.loads(line)
                r["shard"], r["episode"] = sh, sh + n * r["episode"]  # global episode id
                for t in r.get("transcript", []):
                    t["episode"] = r["episode"]
                out.append(r)
    if out:
        with open(dst / stem, "w") as g:
            g.writelines(json.dumps(r) + "\n" for r in out)
for f in (src / "eai").iterdir():  # EAI: one process, copy as is
    (shutil.copytree if f.is_dir() else shutil.copy2)(f, dst / f.name, **({"dirs_exist_ok": True} if f.is_dir() else {}))
for sh in range(n):
    shutil.copytree(src / f"alfworld_shard{sh}", dst / "alfworld_shards" / f"shard{sh}", dirs_exist_ok=True)
print("merged", dst)
EOF
done
for lab in action decision; do
  .venv-eval/bin/python src/analyze_uq_separation.py "$OUT"/base "$OUT"/step375 "$OUT/step$FINAL" --label "$lab" \
    --json "$OUT/uq_separation_$lab.json" > "$OUT/uq_separation_$lab.txt" 2>&1
done
cp "$0" "$OUT/launch.sh"
log "round 2 done -> $OUT"

# 4. branch (whole GPU)
rm -rf /dev/shm/eval_models/"main-step$FINAL"
bash outputs/runs/launch/branch375_trunc.sh
log "branch launched"
