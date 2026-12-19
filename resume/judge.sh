#!/bin/bash
# Serve the Qwen3-30B-A3B judge with SGLang on every visible GPU (2 or 4: TP must divide the
# model's 4 KV heads). Once healthy, writes JUDGE_URL/JUDGE_API_KEY/JUDGE_MODEL_NAME to $1.
#   bash resume/judge.sh <endpoint-file>
source "${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}/resume/env.sh"
EP_FILE="${1:?usage: judge.sh <endpoint-file>}"

MODEL="${JUDGE_MODEL:-$ROOT/models/Qwen3-30B-A3B-Instruct-2507}"
NAME="${JUDGE_SERVED_NAME:-Qwen/Qwen3-30B-A3B-Instruct-2507}"   # keep JUDGE_MODEL_NAME in sync (written to $EP_FILE)
TP="${JUDGE_TP:-$(count_gpus)}"
PORT="$(python -c 'import socket; s=socket.socket(); s.bind(("", 0)); print(s.getsockname()[1])')"
KEY="$(python -c 'import secrets; print(secrets.token_hex(16))')"
[ -d "$MODEL" ] || { echo "error: judge model $MODEL not found" >&2; exit 1; }

# Concurrency/prefill caps avoid the logits-step OOM seen under v3 load (prompt-logprob scoring).
# No expandable_segments: it breaks SGLang's CUDA-graph capture.
# shellcheck disable=SC2086
python -m sglang.launch_server --model-path "$MODEL" --served-model-name "$NAME" \
  --tp "$TP" --host 0.0.0.0 --port "$PORT" --api-key "$KEY" \
  ${JUDGE_ARGS:---mem-fraction-static 0.65 --chunked-prefill-size 4096 --max-running-requests 256} &
PID=$!
trap 'rm -f "$EP_FILE"; kill $PID 2>/dev/null; wait $PID 2>/dev/null' EXIT
trap 'exit 143' TERM INT

echo "judge: starting on $(hostname):$PORT tp=$TP"
until curl -sf -o /dev/null -H "Authorization: Bearer $KEY" "http://127.0.0.1:$PORT/v1/models"; do
  kill -0 $PID 2>/dev/null || { echo "error: sglang exited during startup" >&2; exit 1; }
  sleep 15
done
umask 077
printf 'export %s\n' "JUDGE_URL=http://$(hostname):$PORT/v1/chat/completions" \
  "JUDGE_API_KEY=$KEY" "JUDGE_MODEL_NAME=$NAME" > "$EP_FILE.tmp"
mv "$EP_FILE.tmp" "$EP_FILE"
echo "[$(date '+%F %T')] judge ready -> $EP_FILE"
wait $PID
