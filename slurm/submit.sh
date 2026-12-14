#!/usr/bin/env bash
# Submit this project's Slurm jobs with per-job resources (defaults fit Rorqual:
# 4x H100-80GB, 64 cores per GPU node). Run from anywhere; prints job ids.
#
#   bash slurm/submit.sh smoke [alfworld|eai|both]   1 MIG slice (3g.40gb), 1h
#   bash slurm/submit.sh serve [judge|both]          Qwen3-30B-A3B judge (+labeler if both), 4x H100
#   bash slurm/submit.sh serve-labeler               Qwen3-235B-A22B FP8 labeler, 4x H100
#   bash slurm/submit.sh build     [KEY=VAL ...]     CPU job; waits for labeler + judge
#   bash slurm/submit.sh when2call [KEY=VAL ...]     v2 GRPO, 1 node x 4 H100
#   bash slurm/submit.sh v3        [KEY=VAL ...]     unified TRUST, 1 node x 4 H100; waits for judge
#   bash slurm/submit.sh pipeline                    servers -> build -> v3; servers cancelled when done
#
# Env: ACCOUNT      GPU account (rrg-zhu2048)      CPU_ACCOUNT  CPU account (def-zhu2048)
#      TIME         walltime for build/train/smoke SERVE_TIME   walltime for servers
#      GPUS         GPUs per node (serve/train)    LABELER      pipeline labeler: 235b (default) | 30b
#      NODES        nodes for v3 (2 = 8 GPUs, as upstream; data parallel across nodes, TP within)
#      SBATCH_EXTRA extra sbatch flags             DRY_RUN=1    print sbatch commands only
# Script-level env (MODEL, EPISODES, TASKS, SERVE_MODEL, TP, ...) is passed through.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
mkdir -p outputs/slurm

ACCOUNT="${ACCOUNT:-rrg-zhu2048}"
CPU_ACCOUNT="${CPU_ACCOUNT:-def-zhu2048}"

sb() {  # sb <account> <sbatch args...>
  # shellcheck disable=SC2086
  local cmd=(sbatch --parsable --account="$1" --chdir="$ROOT" ${SBATCH_EXTRA:-} "${@:2}")
  if [ "${DRY_RUN:-0}" = 1 ]; then
    echo "${cmd[*]}" >&2
    echo "DRYRUN$RANDOM"
  else
    "${cmd[@]}"
  fi
}

gpu_node() {  # gpu_node <gpus/node> [nodes]: 16 cores + 120G per GPU, one task per node
  local n="${GPUS:-$1}"
  echo "--nodes=${2:-1} --ntasks-per-node=1 --gpus-per-node=h100:$n --cpus-per-task=$((16 * n)) --mem=$((120 * n))G"
}

submit_serve() {  # submit_serve <role> <default gpus> [sbatch args...]
  # shellcheck disable=SC2046
  sb "$ACCOUNT" --job-name="llm-$1" --time="${SERVE_TIME:-1-00:00:00}" $(gpu_node "$2") \
    --export="ALL,ROLE=$1" "${@:3}" slurm/serve_llm.sbatch
}

submit_build() {  # submit_build [sbatch args...] -- [KEY=VAL ...]
  local args=(); while [ $# -gt 0 ] && [ "$1" != -- ]; do args+=("$1"); shift; done
  [ "${1:-}" = -- ] && shift
  sb "$CPU_ACCOUNT" --job-name=trust-build --time="${TIME:-1-00:00:00}" --cpus-per-task=16 --mem=64G \
    "${args[@]}" slurm/train_trust.sbatch build "$@"
}

submit_train() {  # submit_train <stage> [sbatch args...] -- [KEY=VAL ...]
  local stage="$1"; shift
  local args=(); while [ $# -gt 0 ] && [ "$1" != -- ]; do args+=("$1"); shift; done
  [ "${1:-}" = -- ] && shift
  # shellcheck disable=SC2046
  sb "$ACCOUNT" --job-name="trust-$stage" --time="${TIME:-1-00:00:00}" $(gpu_node 4 "${NODES:-1}") "${args[@]}" \
    slurm/train_trust.sbatch "$stage" "$@"
}

what="${1:?usage: submit.sh smoke|serve|serve-labeler|build|when2call|v3|pipeline [args]}"
shift
case "$what" in
  smoke)         sb "$ACCOUNT" --time="${TIME:-01:00:00}" slurm/smoke.sbatch "${1:-both}" ;;
  serve)         submit_serve "${1:-both}" 4 ;;
  serve-labeler) submit_serve labeler 4 ;;
  build)         submit_build -- "$@" ;;
  when2call|v3)  submit_train "$what" -- "$@" ;;
  pipeline)
    export SERVE_TIME="${SERVE_TIME:-3-00:00:00}"
    case "${LABELER:-235b}" in
      235b)
        judge=$(submit_serve judge 4)
        labeler=$(SERVE_TIME="${LABELER_TIME:-1-00:00:00}" submit_serve labeler 4)
        build=$(submit_build --dependency="after:$judge:$labeler" --export=ALL,STOP_SERVERS=labeler --)
        ;;
      30b)
        judge=$(submit_serve both 4)
        labeler=-
        build=$(submit_build --dependency="after:$judge" --)
        ;;
      *) echo "LABELER must be 235b or 30b" >&2; exit 1 ;;
    esac
    v3=$(submit_train v3 --dependency="afterok:$build" --export=ALL,STOP_SERVERS=judge --)
    echo "judge=$judge labeler=$labeler build=$build v3=$v3" >&2
    echo "note: judge walltime ($SERVE_TIME) must cover build + v3 queue and run time; a v3 run loses its judge if it expires." >&2
    ;;
  *) echo "unknown: $what" >&2; exit 1 ;;
esac
