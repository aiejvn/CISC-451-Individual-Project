#!/bin/bash
#SBATCH --job-name=trust-1gpu
#SBATCH --output=outputs/slurm/%x-%j.out
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
# Fresh TRUST v3 GRPO run on ONE GPU: a Qwen3-30B-A3B FP8 judge (SGLang) and the Qwen3-4B policy share
# GPU 0 (H100/H200; the 30B judge does not fit next to the policy on an A100 80GB). The judge starts first;
# the policy's GPU_MEMORY_UTILIZATION is cumulative (SGLang sizes its KV pool as
# free_now - total * (1 - fraction)), so judge 0.40 + policy 0.55 leaves ~0.15 for the policy engine.
#
#   sbatch resume/train_1gpu.sbatch [KEY=VAL ...]
#   bash   resume/train_1gpu.sbatch [KEY=VAL ...]          # no Slurm
#
# KEY=VAL args are `train:` keys for the per-job TRUST config (they become env vars of the run script).
# Launcher knobs (environment):
#   RUN_TAG=R0               label for logs/experiment name
#   JUDGE_MODEL=<dir>        default: models/Qwen3-30B-A3B-Instruct-2507-FP8 (required on A100)
#   JUDGE_SERVED_NAME=<id>   default: Qwen/Qwen3-30B-A3B-Instruct-2507 (same name as the 8B runs)
#   JUDGE_MEM_FRACTION=0.36  JUDGE_EXTRA_ARGS="..."   (extra sglang.launch_server args)
#   JUDGE_PAYLOAD_EVERY=N    sample every Nth judge request payload; 0 = off
#   EXTRA_HYDRA_ARGS="..."   appended to the base V3_EXTRA_HYDRA_ARGS (e.g. engine log_level=info)
# Run from a private copy: bash reads scripts incrementally, so editing this file mid-run corrupts the run.
if [ -z "${_TRAIN_1GPU_COPY:-}" ]; then
  _copy="$(mktemp /tmp/train_1gpu.XXXXXX.sh)"; cp "$0" "$_copy"
  PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}" _TRAIN_1GPU_COPY="$_copy" exec bash "$_copy" "$@"
fi
source "${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}/resume/env.sh"

JOB="${SLURM_JOB_ID:-local$$}"
TAG="${RUN_TAG:-run}"
CFG="${BASE_CONFIG:-$ROOT/configs/trust/v3_train_cm2_aug_balanced_no_neg.yaml}"
RUN_DIR="$ROOT/outputs/runs/$JOB-1gpu-$TAG"
EP_FILE="$ROOT/outputs/endpoints/judge_$JOB.env"
JLOG="$RUN_DIR/judge.log"
LOCAL_LOG_DIR="$TMPDIR/trust_1gpu_$JOB"   # judge-call logs: local disk (O_APPEND across processes)
mkdir -p "$RUN_DIR" "$(dirname "$EP_FILE")" "$LOCAL_LOG_DIR"
[ -f "$CFG" ] || { echo "error: $CFG missing (bash scripts/setup_trust.sh configs)" >&2; exit 1; }

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
[ "$(count_gpus)" -ge 1 ] || { echo "error: no GPU visible" >&2; exit 1; }
gpu_name="$(nvidia-smi --query-gpu=name --format=csv,noheader -i "${CUDA_VISIBLE_DEVICES%%,*}")"
case "$gpu_name" in
  *A100*) [ -n "${JUDGE_MODEL:-}" ] || { echo "error: no FP8 on A100 and the bf16 30B judge (61 GB) does not fit" \
            "next to the policy; set JUDGE_MODEL (+ JUDGE_SERVED_NAME, JUDGE_MEM_FRACTION) explicitly" >&2; exit 1; } ;;
esac
export JUDGE_MODEL="${JUDGE_MODEL:-$ROOT/models/Qwen3-30B-A3B-Instruct-2507-FP8}"
export JUDGE_SERVED_NAME="${JUDGE_SERVED_NAME:-Qwen/Qwen3-30B-A3B-Instruct-2507}"
export JUDGE_TP=1
# Judge 0.36: ~230k KV tokens vs a measured peak of 215k (main run 1, 256 running requests). At 0.40 the
# GPU-mode actor update OOMed at step 9 with 1.4 GiB free.
export JUDGE_ARGS="--mem-fraction-static ${JUDGE_MEM_FRACTION:-0.36} --chunked-prefill-size 4096 --max-running-requests 256 ${JUDGE_EXTRA_ARGS:-}"

# Judge-call logging (Phase 0.1); read by src/rollout_stats.py.
# Thread caps: the container's pids cgroup (pids.max=6656) counts threads, and the default pools
# (one thread per core per process, 96 here) across Ray workers + two SGLang servers exhaust it.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}" \
  OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-8}" NUMEXPR_MAX_THREADS="${NUMEXPR_MAX_THREADS:-8}" \
  RAYON_NUM_THREADS="${RAYON_NUM_THREADS:-8}"
# ACTOR_NUM_THREADS (unset by default) sets torch threads in the actor worker alone. 64 made the CPU-offload
# update slower (282-520 s vs 218-241 s at 8), so it is not the bottleneck.
# HF caches on local disk: /workspace (geesefs) refuses chmod, which `datasets` does on its cache files.
# Models load by path, so nothing is lost by moving HF_HOME.
export HF_HOME="${HF_HOME_LOCAL:-/root/.cache/huggingface}" HF_DATASETS_CACHE="${HF_HOME_LOCAL:-/root/.cache/huggingface}/datasets"
export JUDGE_CALL_LOG="$LOCAL_LOG_DIR/judge_calls.jsonl"
export JUDGE_PAYLOAD_LOG="$LOCAL_LOG_DIR/judge_payloads.jsonl"
export JUDGE_PAYLOAD_EVERY="${JUDGE_PAYLOAD_EVERY:-0}"

# Background checkpoint writes (patched verl). MAX_CKPT_TO_KEEP=1 below: verl deletes the previous
# checkpoint before writing the next, so at most one exists on disk.
export VERL_ASYNC_CKPT="${VERL_ASYNC_CKPT:-1}" VERL_ASYNC_CKPT_LOG_S=300 VERL_ASYNC_CKPT_TIMEOUT_S=1800

echo "[$(date '+%F %T')] job=$JOB tag=$TAG node=$(hostname) gpu='$gpu_name' run_dir=$RUN_DIR"

# --- judge (first, so the policy engine sees the judge's memory as used) ----------------------
bash "$ROOT/resume/judge.sh" "$EP_FILE" > "$JLOG" 2>&1 &
JUDGE_PID=$!
# resource traces on local disk (geesefs re-uploads a file per append); copied to RUN_DIR every 30 s
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu,power.draw --format=csv -l 5 \
  -i "${CUDA_VISIBLE_DEVICES%%,*}" > "$LOCAL_LOG_DIR/gpu_mem.csv" 2>/dev/null &
SMI_PID=$!
python "$ROOT/src/cpu_trace.py" "$LOCAL_LOG_DIR/cpu.csv" 5 &
CPU_PID=$!
sync_logs() { cp -f "$LOCAL_LOG_DIR"/*.jsonl "$LOCAL_LOG_DIR"/*.csv "$RUN_DIR"/ 2>/dev/null || true; }

cleanup() {
  # Stop training first (its own process group via setsid): otherwise a TERM/INT leaves it running judgeless.
  if [ -n "${TRAIN_PID:-}" ] && kill -0 "$TRAIN_PID" 2>/dev/null; then
    kill -TERM -- "-$TRAIN_PID" 2>/dev/null
    for _ in $(seq 30); do kill -0 "$TRAIN_PID" 2>/dev/null || break; sleep 2; done
    kill -KILL -- "-$TRAIN_PID" 2>/dev/null || true
    ray stop --force >/dev/null 2>&1 || true
  fi
  kill -TERM "$JUDGE_PID" 2>/dev/null || true
  for _ in $(seq 60); do kill -0 "$JUDGE_PID" 2>/dev/null || break; sleep 2; done
  kill "$SMI_PID" "$CPU_PID" 2>/dev/null || true
  sync_logs
  rm -rf "$RAY_TMPDIR" "$LOCAL_LOG_DIR" "${_TRAIN_1GPU_COPY:-}"
  [ -n "${SLURM_JOB_ID:-}" ] && bash "$ROOT/slurm/archive_logs.sh" "$SLURM_JOB_ID" >/dev/null 2>&1 || true
}
trap cleanup EXIT
trap 'exit 143' TERM INT

for _ in $(seq $(( ${JUDGE_WAIT_MIN:-20} * 4 ))); do
  [ -s "$EP_FILE" ] && break
  kill -0 "$JUDGE_PID" 2>/dev/null || { echo "error: judge exited during startup; see $JLOG" >&2; exit 1; }
  sleep 15
done
[ -s "$EP_FILE" ] || { echo "error: judge not ready after ${JUDGE_WAIT_MIN:-20} min; see $JLOG" >&2; exit 1; }
# shellcheck disable=SC1090
source "$EP_FILE"
echo "judge: $JUDGE_URL ($JUDGE_MODEL_NAME); $(grep -m1 -o 'KV Cache is allocated.*' "$JLOG" || true)"

# --- per-job train config ----------------------------------------------------------------------
JOBCFG="$RUN_DIR/job_config.yaml"
umask 077   # holds the judge API key
# TRAIN_ON_GPU=1 (default): the policy engine frees its weights + KV during training, and the actor trains
# entirely on the GPU (params/grads/Adam), moved to CPU only between phases. TRAIN_ON_GPU=0: engine
# resident and FSDP2 CPU offload (update_actor CPU-bound: ~220 s/step at 8 threads).
TRAIN_ON_GPU="${TRAIN_ON_GPU:-1}"
if [ "$TRAIN_ON_GPU" = 1 ]; then OFFLOAD_POLICY=False; else OFFLOAD_POLICY=True; fi
BASE_HYDRA="actor_rollout_ref.actor.strategy=fsdp2 actor_rollout_ref.actor.fsdp_config.offload_policy=$OFFLOAD_POLICY actor_rollout_ref.actor.use_dynamic_bsz=True actor_rollout_ref.actor.ppo_max_token_len_per_gpu=__PPO_TOKLEN__"
TRAIN_ON_GPU="$TRAIN_ON_GPU" ROOT="$ROOT" METRICS_LOG="$LOCAL_LOG_DIR/metrics.jsonl" CPUS="${SLURM_CPUS_PER_TASK:-${RAY_CPUS:-32}}" HYDRA="$BASE_HYDRA ${EXTRA_HYDRA_ARGS:-}" EXP="1gpu-$TAG-$JOB" \
python - "$CFG" "$JOBCFG" "$@" <<'EOF'
import os, sys, yaml
src, dst, *extra = sys.argv[1:]
cfg = yaml.safe_load(open(src)); t = cfg["train"]; env = os.environ; root = env["ROOT"]
out = f"{root}/outputs/trust"
t.update(
    MODEL_PATH=env.get("POLICY_MODEL") or f"{root}/models/Qwen3-4B-Instruct-2507",  # TRUST runs without thinking
    SGLANG_URL=env["JUDGE_URL"], JUDGE_API_KEY=env["JUDGE_API_KEY"], JUDGE_MODEL_NAME=env["JUDGE_MODEL_NAME"],
    NUM_GPUS_PER_NODE=1, RAY_NUM_GPUS=1, RAY_NUM_CPUS=int(env["CPUS"]), TENSOR_MODEL_PARALLEL_SIZE=1,
    # free_cache_engine: the TRUST fork skips the initial sleep in async mode, so the first wake_up resumed
    # never-released weights and crashed SGLang 0.5.5 (KeyError 'weights'). sglang_rollout.py now resumes only
    # released tags (CISC-451), which makes TRAIN_ON_GPU=1 possible.
    # 0.55 cumulative: judge 0.40 + policy (~440k fp8 KV tokens; a step is 8 prompts x n=8 = 64 sequences,
    # worst case 64 x 5120 = 330k); the rest is for FSDP training. 0.70 OOMed in the log-prob pass (policy
    # 56 GiB, 668k tokens), 0.62 in the actor backward (policy 50 GiB, 579k tokens).
    GPU_MEMORY_UTILIZATION=env.get("POLICY_MEM_FRACTION", "0.55"),
    FREE_CACHE_ENGINE="True" if env["TRAIN_ON_GPU"] == "1" else "False",
    ACTOR_PARAM_OFFLOAD="True" if env["TRAIN_ON_GPU"] == "1" else "False",
    ACTOR_OPTIMIZER_OFFLOAD="True" if env["TRAIN_ON_GPU"] == "1" else "False",
    REF_PARAM_OFFLOAD="True",
    OBJECT_STORE_MEMORY=17179869184, JUDGE_SEMAPHORE_SIZE="32", TRAIN_BATCH_SIZE=8, SAVE_FREQ="25",
    MAX_CKPT_TO_KEEP=1, AGENT_NUM_WORKERS=8, RAY_TMPDIR=env["RAY_TMPDIR"],
    EXPERIMENT_NAME=env["EXP"], CHECKPOINT_ROOT=f"{out}/checkpoints/1gpu",
    ROLLOUT_OUTPUT_ROOT=out, TENSORBOARD_DIR=f"{out}/tensorboard/1gpu/{env['EXP']}",
    V3_EXTRA_HYDRA_ARGS=env["HYDRA"].strip(),
    TRAINER_LOGGER="[console,tensorboard,file]", VERL_FILE_LOGGER_PATH=env["METRICS_LOG"],
)
t.pop("NNODES", None)
for kv in extra:
    k, sep, v = kv.partition("=")
    if not sep:
        sys.exit(f"bad override {kv!r}; expected KEY=VAL")
    t[k] = v
# Micro-batch token budget (dynamic bsz): logits memory grows with it, so keep it small. It must hold one
# padded sequence (prompt + response); 16384 and 8192 OOMed (log-prob pass, then actor backward).
need = int(t["MAX_PROMPT_LENGTH"]) + int(t["MAX_RESPONSE_LENGTH"])
toklen = max(int(env.get("PPO_MAX_TOKEN_LEN") or need), need)
t["V3_EXTRA_HYDRA_ARGS"] = t["V3_EXTRA_HYDRA_ARGS"].replace("__PPO_TOKLEN__", str(toklen))
with open(dst, "w") as f:
    yaml.safe_dump(cfg, f, sort_keys=False)
show = ("MODEL_PATH", "ROLLOUT_N", "MAX_RESPONSE_LENGTH", "ROLLOUT_MAX_NUM_SEQS", "GPU_MEMORY_UTILIZATION",
        "TOTAL_TRAINING_STEPS", "SAVE_FREQ", "TOOL_SIM_MAX_TOKENS", "CHECK_MAX_TOKENS", "V3_EXTRA_HYDRA_ARGS")
print(f"config -> {dst}")
for k in show:
    if k in t:
        print(f"  {k}={t[k]}")
EOF

# --- train (stop if the judge dies: reward code would soft-fail every judge call) ---------------
(cd "$ROOT/external/TRUST" && exec setsid bash run_job.sh train "$JOBCFG") > "$RUN_DIR/train.log" 2>&1 &
TRAIN_PID=$!
echo "train: log $RUN_DIR/train.log"
while kill -0 "$TRAIN_PID" 2>/dev/null; do
  if ! kill -0 "$JUDGE_PID" 2>/dev/null; then
    echo "[watchdog] judge exited; stopping training (see $JLOG)" >&2
    kill -TERM -- "-$TRAIN_PID" 2>/dev/null
    wait "$TRAIN_PID" 2>/dev/null; ray stop --force >/dev/null 2>&1 || true
    exit 1
  fi
  sync_logs
  sleep 30 & wait $!
done
status=0; wait "$TRAIN_PID" || status=$?
echo "[$(date '+%F %T')] exit=$status run_dir=$RUN_DIR"
exit "$status"
