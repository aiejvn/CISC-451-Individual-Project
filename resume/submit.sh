#!/usr/bin/env bash
# Resume TRUST v3 + judge on 6-8 H100s (4 train + JUDGE_GPUS=2|4 judge). Prints job ids.
#
#   bash resume/submit.sh reshard            CPU job: shard the latest checkpoint for 4 ranks (once)
#   bash resume/submit.sh run [KEY=VAL ...]  het job: 1 node x 4 H100 trainer + 1 node judge
#   bash resume/submit.sh all [KEY=VAL ...]  reshard, then run once it succeeds
# Each run segment resumes from the latest checkpoint (saved every 25 steps) and starts its own
# judge; SEGMENTS of them are chained with afterany. Rorqual caps het jobs at 1 day.
#
# Env: ACCOUNT (rrg-zhu2048)  CPU_ACCOUNT (def-zhu2048)  TIME (1-00:00:00)  JUDGE_GPUS (4)
#      SEGMENTS (2)  chained run jobs; ~238 steps left at step 325, est. 8-10 min/step on 4 GPUs
#      SINGLE_NODE=1  one node with 4+JUDGE_GPUS GPUs instead of a het job (8-GPU machines)
#      DEPENDENCY     extra --dependency for run      DRY_RUN=1  sbatch --test-only
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
mkdir -p outputs/slurm

J="${JUDGE_GPUS:-4}"
case "$J" in 2|4) ;; *) echo "JUDGE_GPUS must be 2 or 4 (tensor parallel must divide 4 KV heads)" >&2; exit 1 ;; esac
test_only=(); [ "${DRY_RUN:-0}" = 1 ] && test_only=(--test-only)

node() {  # node <gpus>: 16 cores + 120G per GPU, one task
  echo "--nodes=1 --ntasks-per-node=1 --gpus-per-node=h100:$1 --cpus-per-task=$((16 * $1)) --mem=$((120 * $1))G"
}

reshard() {
  sbatch --parsable "${test_only[@]}" --account="${CPU_ACCOUNT:-def-zhu2048}" --chdir="$ROOT" resume/reshard.sbatch
}

run() {  # run [sbatch args...] -- [KEY=VAL ...]
  local args=(); while [ $# -gt 0 ] && [ "$1" != -- ]; do args+=("$1"); shift; done
  [ "${1:-}" = -- ] && shift
  [ -n "${DEPENDENCY:-}" ] && args+=(--dependency="$DEPENDENCY")
  local c=(--account="${ACCOUNT:-rrg-zhu2048}" --time="${TIME:-1-00:00:00}") res
  # shellcheck disable=SC2046
  if [ "${SINGLE_NODE:-0}" = 1 ]; then
    res=( "${c[@]}" $(node $((4 + J))) )
  else  # het components: trainer first (runs the script), judge second
    res=( "${c[@]}" $(node 4) : "${c[@]}" $(node "$J") )
  fi
  sbatch --parsable "${test_only[@]}" --chdir="$ROOT" --job-name=trust-resume "${args[@]}" \
    "${res[@]}" resume/resume.sbatch "$@"
}

what="${1:?usage: submit.sh reshard|run|all [KEY=VAL ...]}"; shift
case "$what" in
  reshard) reshard ;;
  run|all)
    dep=()
    [ "$what" = all ] && { r=$(reshard); echo "reshard=$r" >&2; dep=(--dependency="afterok:$r"); }
    for i in $(seq "${SEGMENTS:-2}"); do
      j=$(run "${dep[@]}" -- "$@"); echo "segment $i: $j" >&2; echo "$j"
      [ "${DRY_RUN:-0}" = 1 ] || dep=(--dependency="afterany:${j%%[^0-9]*}")
    done ;;
  *) echo "unknown: $what" >&2; exit 1 ;;
esac
