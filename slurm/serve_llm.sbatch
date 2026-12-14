#!/bin/bash
#SBATCH --job-name=llm-serve
#SBATCH --time=1-00:00:00
#SBATCH --nodes=1
#SBATCH --gpus-per-node=h100:2
#SBATCH --cpus-per-task=32
#SBATCH --mem=240G
#SBATCH --output=outputs/slurm/%x-%j.out
# Serve an LLM for TRUST inside the cluster with SGLang (compute nodes can't reach
# outside APIs). Prefer: bash slurm/submit.sh serve | serve-labeler
#
# ROLE decides which endpoint file(s) it writes to outputs/endpoints/ once healthy:
#   judge    judge.env    JUDGE_*   rollout judge (build-stage preflight + v3 training)
#   labeler  labeler.env  LABEL_*   key-turn labeler (build stage only)
#   both     both files   (default) one model does both jobs
# train_trust.sbatch waits for and sources them. A file is removed when the job
# that wrote it ends, unless a newer server has replaced it.
#
# Env: ROLE, SERVE_MODEL (local model dir), SERVED_NAME (name clients send),
#      TP (default: all GPUs on the node), PORT,
#      SERVE_ARGS (extra launch_server flags; default: --mem-fraction-static 0.65
#      --chunked-prefill-size 4096 --max-running-requests 256)
#   judge/both: models/Qwen3-30B-A3B-Instruct-2507       served as Qwen/Qwen3-30B-A3B-Instruct-2507
#   labeler:    models/Qwen3-235B-A22B-Instruct-2507-FP8 served as Qwen/Qwen3-235B-A22B-Instruct-2507
source "${PROJECT_ROOT:-$SLURM_SUBMIT_DIR}/slurm/common.sh"

ROLE="${ROLE:-both}"
case "$ROLE" in
  judge|both) DEF_MODEL=Qwen3-30B-A3B-Instruct-2507;      DEF_NAME=Qwen/Qwen3-30B-A3B-Instruct-2507 ;;
  labeler)    DEF_MODEL=Qwen3-235B-A22B-Instruct-2507-FP8; DEF_NAME=Qwen/Qwen3-235B-A22B-Instruct-2507 ;;
  *) echo "error: ROLE must be judge|labeler|both" >&2; exit 1 ;;
esac
SERVE_MODEL="${SERVE_MODEL:-$ROOT/models/$DEF_MODEL}"
SERVED_NAME="${SERVED_NAME:-$DEF_NAME}"
TP="${TP:-$NGPU}"
PORT="${PORT:-$(python -c 'import socket; s=socket.socket(); s.bind(("", 0)); print(s.getsockname()[1])')}"
API_KEY="$(python -c 'import secrets; print(secrets.token_hex(16))')"
EP_DIR="${ENDPOINT_DIR:-$ROOT/outputs/endpoints}"   # separate dirs = separate servers per run
HOST="$(hostname)"

[ -d "$SERVE_MODEL" ] || { echo "error: $SERVE_MODEL not found (bash scripts/setup_trust.sh judge|labeler)" >&2; exit 1; }

FILES=()
[[ "$ROLE" == judge || "$ROLE" == both ]] && FILES+=("$EP_DIR/judge.env")
[[ "$ROLE" == labeler || "$ROLE" == both ]] && FILES+=("$EP_DIR/labeler.env")

# Default headroom. Under v3 load the judge gets hundreds of concurrent requests, including
# prompt-logprob scoring (max_tokens=0, logprobs=1: fp32 logits over the 152k vocab for every
# prompt token). With SGLang's defaults it OOM'd in the logits step at ~546 running requests,
# with only 20% KV usage, so cap concurrency and prefill chunk size instead of KV.
SERVE_ARGS="${SERVE_ARGS---mem-fraction-static 0.65 --chunked-prefill-size 4096 --max-running-requests 256}"
# (No expandable_segments: SGLang's custom all-reduce IPC-shares buffers, which fails under it
#  with "Capture cuda graph failed: invalid argument".)

# shellcheck disable=SC2086
python -m sglang.launch_server --model-path "$SERVE_MODEL" --served-model-name "$SERVED_NAME" \
  --tp "$TP" --host 0.0.0.0 --port "$PORT" --api-key "$API_KEY" ${SERVE_ARGS:-} &
SERVER_PID=$!

cleanup() {
  for f in "${FILES[@]}"; do
    grep -qs "SERVER_JOB=$SLURM_JOB_ID\$" "$f" && rm -f "$f"
  done
  kill "$SERVER_PID" 2>/dev/null
  wait "$SERVER_PID" 2>/dev/null
  rm -rf "$RAY_TMPDIR"
  archive_job_logs
}
trap cleanup EXIT
trap 'exit 143' TERM INT   # Slurm sends TERM at the time limit; exit runs cleanup

echo "waiting for sglang on $HOST:$PORT (role=$ROLE tp=$TP model=$SERVE_MODEL) ..."
until curl -sf -o /dev/null -H "Authorization: Bearer $API_KEY" "http://127.0.0.1:$PORT/v1/models"; do
  kill -0 "$SERVER_PID" 2>/dev/null || { echo "error: sglang exited during startup" >&2; exit 1; }
  sleep 15
done

write_env() {  # write_env <file> <var prefix> <url var> <url>
  printf '%s\n' \
    "# Written by slurm/serve_llm.sbatch (job $SLURM_JOB_ID, $SERVED_NAME); removed when it ends." \
    "export $3=$4" \
    "export $2_API_KEY=$API_KEY" \
    "export $2_MODEL_NAME=$SERVED_NAME" \
    "export $2_SERVER_JOB=$SLURM_JOB_ID" > "$1"
}
mkdir -p "$EP_DIR"
umask 077
for f in "${FILES[@]}"; do
  case "$f" in
    */judge.env)   write_env "$f" JUDGE JUDGE_URL "http://$HOST:$PORT/v1/chat/completions" ;;
    */labeler.env) write_env "$f" LABEL LABEL_BASE_URL "http://$HOST:$PORT/v1" ;;
  esac
done
echo "[$(date '+%F %T')] serving $SERVED_NAME at http://$HOST:$PORT/v1 -> ${FILES[*]}"
wait "$SERVER_PID"
