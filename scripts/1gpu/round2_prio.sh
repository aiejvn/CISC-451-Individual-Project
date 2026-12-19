#!/bin/bash
# Round 2 = final eval + RQ2 (UQ-signal comparison), then the anti-padding branch (user, 2026-12-18).
#   1. wait for the main run (launcher pid $MAIN_PID) to exit; check the step-563 checkpoint; merge it to HF
#   2. eval base / step 375 / step 563 on the free GPU: ALFWorld valid_unseen 60 games (2 shards) and
#      EAI VirtualHome 200 tasks, seed 0, --force-continue, --uq-samples 10, --verbalized
#   3. eai-eval scoring, per-task success join, shard merge, UQ analysis (both labels)
#   4. launch outputs/runs/launch/branch375_trunc.sh (needs the whole GPU, so only after 2)
set -u
ROOT=/root/CISC-451-Individual-Project; cd "$ROOT"

CK=$ROOT/outputs/trust/checkpoints/1gpu/v3_agent_uq/1gpu-main-local231755
OUT=$ROOT/outputs/eval/round2; WORK=/root/eval_runs/round2
PROMPTS=/root/eval_runs/prep/eai/virtualhome/generate_prompts/action_sequencing/helm_prompt.json
ALF_EPISODES=${ALF_EPISODES:-60}; EAI_TASKS=${EAI_TASKS:-200}; K=${K:-10}; ALF_SHARDS=${ALF_SHARDS:-2}
export ALFWORLD_DATA=$ROOT/rorqual-migration/data/alfworld HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
log() { echo "[$(date '+%F %T')] $*"; }
mkdir -p "$WORK" "$OUT"

# round2_prio.sh (user, 2026-12-18 ~23:15 UTC: "prioritize base and 563 over 375"). Replaces round2_finish.sh.
#   now: kill step375 EAI (43/200 done; frees GPU memory), SIGSTOP the 2 step375 ALFWorld shards (progress kept),
#        rerun step563 EAI (the 22:34 OOM victim) at once
#   when base + step563 are done: score + merge them, preliminary UQ analysis on base vs step563
#   then: SIGCONT step375 ALFWorld, rerun step375 EAI; when done: score + merge step375, full analysis,
#         backup + /export refresh + branch (branch skipped if any eval part failed)
FINAL=563
declare -A MODELS=([base]=/dev/shm/models/Qwen3-4B-Instruct-2507 [step375]=/dev/shm/eval_models/main-step375 \
                   ["step$FINAL"]=/dev/shm/eval_models/main-step$FINAL)
COMMON=(--uq-samples "$K" --verbalized --seed 0)
BASE_PIDS="${BASE_PIDS:?}"; S563_PIDS="${S563_PIDS:?}"; S375_ALF_PIDS="${S375_ALF_PIDS:?}"; S375_EAI_PID="${S375_EAI_PID:?}"
alive() { n=0; for p in "$@"; do kill -0 "$p" 2>/dev/null && n=$((n+1)); done; echo $n; }
waitall() { while [ "$(alive "$@")" -gt 0 ]; do sleep 60; done; }
rerun_eai() {  # rerun_eai <name>: fresh EAI run, old dir kept as eai.<tag>; echoes pid
  local d=$WORK/$1/eai; [ -d "$d" ] && mv "$d" "$d.$2-$(date +%H%M)"; mkdir -p "$d"
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv-eval/bin/python src/smoke_trust_embodied.py eai \
    --model "${MODELS[$1]}" --tasks "$EAI_TASKS" --eai-prompts "$PROMPTS" "${COMMON[@]}" --out "$d" > "$d/run.log" 2>&1 &
  echo $!
}
fail=0
check() { for n in "$@"; do for f in $WORK/$n/alfworld_shard*/run.log $WORK/$n/eai/run.log; do
            grep -q Traceback "$f" && { log "error in $f"; fail=1; }; done; done; }
score_one() {
  local name=$1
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
}
analyse() {  # analyse <suffix> <model dirs...>
  local suf=$1; shift
  for lab in action decision; do
    .venv-eval/bin/python src/analyze_uq_separation.py "$@" --label "$lab" \
      --json "$OUT/uq_separation_$lab$suf.json" > "$OUT/uq_separation_$lab$suf.txt" 2>&1
  done
}

kill "$S375_EAI_PID" 2>/dev/null; kill -STOP $S375_ALF_PIDS
log "step375: EAI stopped (rerun later), ALFWorld shards paused ($S375_ALF_PIDS)"
sleep 20
r563=$(rerun_eai step$FINAL oom); log "step$FINAL EAI rerun pid $r563"
waitall $BASE_PIDS $S563_PIDS $r563
check base step$FINAL; log "base + step$FINAL generation done (fail=$fail)"
for name in base step$FINAL; do score_one $name; done
analyse _base_vs_563 "$OUT/base" "$OUT/step$FINAL"
log "preliminary analysis -> $OUT/uq_separation_*_base_vs_563.txt"

kill -CONT $S375_ALF_PIDS; r375=$(rerun_eai step375 partial)
log "step375: ALFWorld resumed, EAI rerun pid $r375"
waitall $S375_ALF_PIDS $r375
check step375; log "step375 generation done (fail=$fail)"
score_one step375
analyse "" "$OUT/base" "$OUT/step375" "$OUT/step$FINAL"
cp "$0" "$OUT/launch.sh"
log "round 2 done -> $OUT"
[ "$fail" = 0 ] || { log "eval failures above: branch NOT launched (rerun the failed part first)"; exit 1; }
rm -rf /dev/shm/eval_models/"main-step$FINAL"
bash outputs/runs/launch/branch375_trunc.sh
log "branch launched"
