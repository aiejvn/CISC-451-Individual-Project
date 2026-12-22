#!/bin/bash
# Train Qwen3-8B with TRUST GRPO or outcome-only GRPO on one node with 2x NVIDIA H200.
#   GPU 0: the policy (FSDP2 training + SGLang rollouts, colocated)
#   GPU 1: the Qwen3-30B-A3B-Instruct-2507 FP8 judge (SGLang), which scores CM2 checklists
#
#   bash train/train_2xh200.sh setup              # clone + patch TRUST, download models (once)
#   bash train/train_2xh200.sh trust   [KEY=VAL]  # TRUST GRPO: R = R_CM2 + key-turn R_UQ
#   bash train/train_2xh200.sh outcome [KEY=VAL]  # outcome-only GRPO: R = R_CM2 (key-turn reward weight 0)
#
# KEY=VAL overrides any `train:` key of train/base_config.yaml (e.g. SAVE_FREQ=50).
# Needs a Python env with TRUST's requirements (external/TRUST/requirements.txt), SGLang and `hf` (huggingface_hub),
# and HF_TOKEN if a download is gated. Training data is the shipped data/training/ set; nothing is relabeled.
# Outputs: outputs/trust/ (checkpoints, rollouts, tensorboard), outputs/runs/<mode>-<time>/ (logs, job config).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODE="${1:?usage: bash train/train_2xh200.sh setup|trust|outcome [KEY=VAL ...]}"; shift
TRUST_COMMIT=ea98f045f73413c67b2fd5bf74ddea1c51834af7
POLICY="${POLICY_MODEL:-$ROOT/models/cold-start-qwen3-8b}"
JUDGE="${JUDGE_MODEL:-$ROOT/models/Qwen3-30B-A3B-Instruct-2507-FP8}"
JUDGE_NAME=Qwen/Qwen3-30B-A3B-Instruct-2507

if [ "$MODE" = setup ]; then
  if [ ! -d "$ROOT/external/TRUST/.git" ]; then
    git clone https://github.com/yjzscode/TRUST "$ROOT/external/TRUST"
    git -C "$ROOT/external/TRUST" checkout -q "$TRUST_COMMIT"
    git -C "$ROOT/external/TRUST" apply "$ROOT/train/trust.patch"   # every change our run made to TRUST
  fi
  # TRUST's CM2 cold-start SFT checkpoint of Qwen3-8B, and the FP8 judge
  hf download namezz/cold-start-qwen-8b-base-inittag-keepthink-lr1e-5-gpu4-bs2-ga8-ep2-wr0.1-cut12000 --local-dir "$POLICY"
  hf download Qwen/Qwen3-30B-A3B-Instruct-2507-FP8 --local-dir "$JUDGE"
  exit 0
fi
case "$MODE" in trust|outcome) ;; *) echo "error: mode must be setup, trust or outcome" >&2; exit 1 ;; esac
[ -d "$ROOT/external/TRUST" ] && [ -d "$POLICY" ] && [ -d "$JUDGE" ] || { echo "error: run setup first" >&2; exit 1; }
[ "$(nvidia-smi -L | wc -l)" -ge 2 ] || { echo "error: needs 2 GPUs" >&2; exit 1; }

RUN="$MODE-$(date +%Y%m%d-%H%M%S)"
RUN_DIR="$ROOT/outputs/runs/$RUN"; mkdir -p "$RUN_DIR" "$ROOT/outputs/trust/data"
export RAY_TMPDIR="/tmp/ray_$RUN" OMP_NUM_THREADS=8 MKL_NUM_THREADS=8

# --- judge on GPU 1 ----------------------------------------------------------------------------------
PORT="$(python -c 'import socket; s=socket.socket(); s.bind(("", 0)); print(s.getsockname()[1])')"
KEY="$(python -c 'import secrets; print(secrets.token_hex(16))')"
CUDA_VISIBLE_DEVICES=1 python -m sglang.launch_server --model-path "$JUDGE" --served-model-name "$JUDGE_NAME" \
  --tp 1 --host 127.0.0.1 --port "$PORT" --api-key "$KEY" --mem-fraction-static 0.85 \
  --chunked-prefill-size 4096 --max-running-requests 256 > "$RUN_DIR/judge.log" 2>&1 &
JUDGE_PID=$!
cleanup() { [ -n "${TRAIN_PID:-}" ] && kill -TERM -- "-$TRAIN_PID" 2>/dev/null; kill "$JUDGE_PID" 2>/dev/null; ray stop --force >/dev/null 2>&1 || true; }
trap cleanup EXIT
until curl -sf -o /dev/null -H "Authorization: Bearer $KEY" "http://127.0.0.1:$PORT/v1/models"; do
  kill -0 "$JUDGE_PID" 2>/dev/null || { echo "error: judge failed to start; see $RUN_DIR/judge.log" >&2; exit 1; }
  sleep 15
done
echo "judge ready on GPU 1 (port $PORT)"

# --- job config --------------------------------------------------------------------------------------
# outcome: zero the key-turn decision reward, leaving CM2's checklist reward (the outcome) as the only reward
HYDRA="actor_rollout_ref.actor.strategy=fsdp2 actor_rollout_ref.actor.fsdp_config.offload_policy=False"
HYDRA+=" actor_rollout_ref.actor.use_dynamic_bsz=True actor_rollout_ref.actor.ppo_max_token_len_per_gpu=5120"
[ "$MODE" = outcome ] && HYDRA+=" +reward_model.reward_kwargs.cm2_when2call_reward_weight=0.0"
ROOT="$ROOT" RUN="$RUN" POLICY="$POLICY" JUDGE_NAME="$JUDGE_NAME" HYDRA="$HYDRA" \
SGLANG_URL="http://127.0.0.1:$PORT/v1/chat/completions" JUDGE_API_KEY="$KEY" \
python - "$ROOT/train/base_config.yaml" "$RUN_DIR/job_config.yaml" "$@" <<'EOF'
import os, sys, yaml
src, dst, *extra = sys.argv[1:]
e = os.environ
cfg = yaml.safe_load(open(src).read().replace("__ROOT__", e["ROOT"]))
t = cfg["train"]
t.update(MODEL_PATH=e["POLICY"], JUDGE_MODEL_NAME=e["JUDGE_NAME"], SGLANG_URL=e["SGLANG_URL"],
         JUDGE_API_KEY=e["JUDGE_API_KEY"], NUM_GPUS_PER_NODE=1, RAY_NUM_GPUS=1, RAY_NUM_CPUS=32,
         TENSOR_MODEL_PARALLEL_SIZE=1, GPU_MEMORY_UTILIZATION="0.45", RAY_TMPDIR=e["RAY_TMPDIR"],
         EXPERIMENT_NAME=e["RUN"], CHECKPOINT_ROOT=f"{e['ROOT']}/outputs/trust/checkpoints",
         TENSORBOARD_DIR=f"{e['ROOT']}/outputs/trust/tensorboard/{e['RUN']}", V3_EXTRA_HYDRA_ARGS=e["HYDRA"])
for kv in extra:
    k, sep, v = kv.partition("=")
    if not sep:
        sys.exit(f"bad override {kv!r}; expected KEY=VAL")
    t[k] = v
os.umask(0o077)  # holds the judge API key
yaml.safe_dump(cfg, open(dst, "w"), sort_keys=False)
print(f"config -> {dst}")
EOF

# --- train on GPU 0 ----------------------------------------------------------------------------------
(cd "$ROOT/external/TRUST" && CUDA_VISIBLE_DEVICES=0 exec setsid bash run_job.sh train "$RUN_DIR/job_config.yaml") \
  > "$RUN_DIR/train.log" 2>&1 &
TRAIN_PID=$!
echo "training ($MODE) on GPU 0; log: $RUN_DIR/train.log"
while kill -0 "$TRAIN_PID" 2>/dev/null; do
  kill -0 "$JUDGE_PID" 2>/dev/null || { echo "error: judge exited; stopping (see $RUN_DIR/judge.log)" >&2; exit 1; }
  sleep 30
done
wait "$TRAIN_PID"
