#!/usr/bin/env bash
# Archive run logs from /scratch (purged after 60 days idle) into logs/runs/ on /project.
#
#   bash slurm/archive_logs.sh            # all jobs with logs in outputs/slurm/
#   bash slurm/archive_logs.sh <jobid>    # one job (called automatically when a job exits)
#
# Per job: logs/runs/<jobid>-<jobname>/ with the Slurm log, Ray per-node logs, the per-job
# TRUST config, and the MCP server log. Endpoint API keys are redacted in the copies.
# logs/runs/ledger.tsv gets one line per job from sacct (id, name, state, exit, start, end,
# elapsed, nodes, account). Safe to rerun; copies are refreshed.
set -uo pipefail

ROOT="${PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
SRC="$ROOT/outputs/slurm"
DST="$ROOT/logs/runs"
mkdir -p "$DST"

redact() {  # redact <src> <dst>: copy with 32-hex API keys masked
  sed -E 's/(API_KEY[^0-9a-f]{1,8})[0-9a-f]{32}/\1<redacted>/g; s/(Bearer )[0-9a-f]{32}/\1<redacted>/g' "$1" > "$2"
}

archive_one() {
  local job="$1" out name dir f
  out="$(ls "$SRC"/*-"$job".out 2>/dev/null | head -1)"
  [ -n "$out" ] || return 0
  name="$(basename "$out" .out)"; name="${name%-"$job"}"
  dir="$DST/$job-$name"
  mkdir -p "$dir"
  redact "$out" "$dir/slurm.out"
  for f in "$SRC"/ray-"$job"-*.log "$SRC"/judge-"$job".log; do [ -f "$f" ] && redact "$f" "$dir/$(basename "$f")"; done
  for f in "$ROOT"/outputs/trust/job_configs/*_"$job".yaml; do [ -f "$f" ] && redact "$f" "$dir/$(basename "$f")"; done
  for f in "$ROOT"/outputs/trust/mcp_runtime/"$job"/*.log; do [ -f "$f" ] && redact "$f" "$dir/$(basename "$f")"; done
}

ledger() {
  local tmp="$DST/.ledger.tmp" ids
  ids="$(ls "$SRC"/*.out 2>/dev/null | sed -E 's/.*-([0-9]+)\.out$/\1/' | sort -u | paste -sd, -)"
  [ -n "$ids" ] || return 0
  {
    printf 'jobid\tname\tstate\texit\tstart\tend\telapsed\tnodes\taccount\n'
    sacct -n -X -P -j "$ids" -o jobid,jobname,state,exitcode,start,end,elapsed,nodelist,account 2>/dev/null | tr '|' '\t'
  } > "$tmp" && mv "$tmp" "$DST/ledger.tsv"
}

if [ $# -gt 0 ]; then
  for j in "$@"; do archive_one "$j"; done
else
  for out in "$SRC"/*.out; do
    [ -f "$out" ] || continue
    archive_one "$(basename "$out" .out | sed -E 's/.*-([0-9]+)$/\1/')"
  done
fi
ledger
echo "archived to $DST ($(ls -d "$DST"/*/ 2>/dev/null | wc -l) jobs)"
