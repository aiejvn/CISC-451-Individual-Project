#!/bin/bash
# round2_final.sh: last stage of round 2, replacing round2_prio.sh at ~01:20 UTC on 2026-12-19. round2_prio's merge
# used shutil.copy2, which fails on geesefs (utime), so EAI files never reached outputs/eval/round2.
# base and step563 were re-merged by hand with src/merge_round2.py. This script waits for the step375
# processes, scores and merges step375 the same way, runs the full 3-model analysis, then the branch
# (which first refreshes /export and backs up to /workspace).
set -u
ROOT=/root/CISC-451-Individual-Project; cd "$ROOT"
OUT=$ROOT/outputs/eval/round2; WORK=/root/eval_runs/round2
S375_PIDS="${S375_PIDS:?}"
log() { echo "[$(date '+%F %T')] $*"; }
while :; do n=0; for p in $S375_PIDS; do kill -0 "$p" 2>/dev/null && n=$((n+1)); done; [ $n = 0 ] && break; sleep 60; done
fail=0
for f in $WORK/step375/alfworld_shard*/run.log $WORK/step375/eai/run.log; do grep -q Traceback "$f" && { log "error in $f"; fail=1; }; done
log "step375 generation done (fail=$fail)"
d=$WORK/step375/eai
(cd "$d" && timeout 3600 "$ROOT/.venv-eai/bin/eai-eval" --dataset virtualhome --eval-type action_sequencing --mode evaluate_results \
   --llm-response-path "$d/eai_responses" --output-dir "$d/eai_eval" --num-workers 4 > "$d/eai_score.log" 2>&1)
python3 src/join_eai_success.py "$d"
python3 src/merge_round2.py "$WORK/step375" "$OUT/step375" 2 || fail=1
for lab in action decision; do
  .venv-eval/bin/python src/analyze_uq_separation.py "$OUT"/base "$OUT"/step375 "$OUT"/step563 --label "$lab" \
    --json "$OUT/uq_separation_$lab.json" > "$OUT/uq_separation_$lab.txt" 2>&1 || fail=1
done
cp outputs/eval/round2_launch.sh outputs/eval/round2_prio.sh "$0" "$OUT/" 2>/dev/null
log "round 2 done -> $OUT (fail=$fail)"
[ "$fail" = 0 ] || { log "failures above: branch NOT launched"; exit 1; }
rm -rf /dev/shm/eval_models/main-step563
bash outputs/runs/launch/branch375_trunc.sh
log "branch launched"
