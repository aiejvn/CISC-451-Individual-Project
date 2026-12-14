#!/bin/bash
#SBATCH --job-name=trust-resume
#SBATCH --output=outputs/slurm/%x-%j.out
# Resume TRUST v3 GRPO from its latest checkpoint, with the judge in the same job, on 6-8 H100s:
# 4 GPUs train (FSDP world size 4), 2 or 4 GPUs serve the judge. Submit with resume/submit.sh.
#   heterogeneous job (4-GPU nodes): this script runs on the trainer node, judge on het group 1
#   single node with 6-8 GPUs:        GPUs 0-3 train, the rest serve the judge
#   no Slurm:                         bash resume/resume.sbatch [KEY=VAL ...] on a 6-8 GPU box
# KEY=VAL args override the TRUST train config (e.g. TENSOR_MODEL_PARALLEL_SIZE=2).
source "${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}/resume/env.sh"

JOB="${SLURM_JOB_ID:-local$$}"
TRAIN_GPUS=4   # must divide the 128-trajectory batch, and the checkpoint must be sharded for it
CFG="$ROOT/configs/trust/v3_train_cm2_aug_balanced_no_neg.yaml"
CKPT="${CKPT_DIR:-$ROOT/outputs/trust/checkpoints/v3_grpo_6/v3_agent_uq/train-cm2-aug-balanced-no-neg_6}"
EP_FILE="$ROOT/outputs/endpoints/judge_$JOB.env"
JLOG="$ROOT/outputs/slurm/judge-$JOB.log"
mkdir -p "$(dirname "$EP_FILE")"

# Background checkpoint writes (patched verl): training continues while shards go to Lustre.
export VERL_ASYNC_CKPT="${VERL_ASYNC_CKPT:-1}" VERL_ASYNC_CKPT_LOG_S=300 VERL_ASYNC_CKPT_TIMEOUT_S=1800

[ -f "$CFG" ] || { echo "error: $CFG missing (bash scripts/setup_trust.sh configs)" >&2; exit 1; }
step="$(cat "$CKPT/latest_checkpointed_iteration.txt")"
[ -f "$CKPT/global_step_$step/actor/model_world_size_${TRAIN_GPUS}_rank_0.pt" ] || {
  echo "error: global_step_$step is not sharded for $TRAIN_GPUS ranks; run: bash resume/submit.sh reshard" >&2; exit 1; }
echo "[$(date '+%F %T')] job=$JOB node=$(hostname) resuming from $CKPT/global_step_$step"

# --- judge -------------------------------------------------------------------------------------
if [ "${SLURM_HET_SIZE:-1}" -gt 1 ]; then
  srun --het-group=1 --nodes=1 --ntasks=1 bash "$ROOT/resume/judge.sh" "$EP_FILE" > "$JLOG" 2>&1 &
  echo "judge: het group 1 (${SLURM_JOB_NODELIST_HET_GROUP_1:-?}), log $JLOG"
else
  n="$(count_gpus)"
  [ "$n" -ge $((TRAIN_GPUS + 2)) ] || { echo "error: need >= $((TRAIN_GPUS + 2)) GPUs on this node, have $n" >&2; exit 1; }
  jg=$(( n - TRAIN_GPUS >= 4 ? 4 : 2 ))
  CUDA_VISIBLE_DEVICES="$(seq -s, "$TRAIN_GPUS" $((TRAIN_GPUS + jg - 1)))" \
    bash "$ROOT/resume/judge.sh" "$EP_FILE" > "$JLOG" 2>&1 &
  export CUDA_VISIBLE_DEVICES="$(seq -s, 0 $((TRAIN_GPUS - 1)))"
  echo "judge: local GPUs $TRAIN_GPUS-$((TRAIN_GPUS + jg - 1)), trainer GPUs $CUDA_VISIBLE_DEVICES, log $JLOG"
fi
JUDGE_PID=$!

stop_judge() {
  kill -TERM "$JUDGE_PID" 2>/dev/null || true   # srun forwards TERM; judge.sh stops SGLang
  for _ in $(seq 60); do kill -0 "$JUDGE_PID" 2>/dev/null || break; sleep 2; done
  rm -rf "$RAY_TMPDIR"
  [ -n "${SLURM_JOB_ID:-}" ] && bash "$ROOT/slurm/archive_logs.sh" "$SLURM_JOB_ID" >/dev/null 2>&1 || true
}
trap stop_judge EXIT
trap 'exit 143' TERM

for _ in $(seq "${JUDGE_WAIT_MIN:-45}"); do
  [ -s "$EP_FILE" ] && break
  kill -0 "$JUDGE_PID" 2>/dev/null || { echo "error: judge exited during startup; see $JLOG" >&2; exit 1; }
  sleep 60
done
[ -s "$EP_FILE" ] || { echo "error: judge not ready after ${JUDGE_WAIT_MIN:-45} min; see $JLOG" >&2; exit 1; }
# shellcheck disable=SC1090
source "$EP_FILE"
echo "judge: $JUDGE_URL"

# --- per-job train config ----------------------------------------------------------------------
JOBCFG="$ROOT/outputs/trust/job_configs/resume_$JOB.yaml"
mkdir -p "$(dirname "$JOBCFG")"
umask 077   # holds the judge API key
CPUS="${SLURM_CPUS_PER_TASK:-$(nproc)}" python - "$CFG" "$JOBCFG" "$TRAIN_GPUS" "$@" <<'EOF'
import os, sys, yaml
src, dst, gpus, *extra = sys.argv[1:]
cfg = yaml.safe_load(open(src)); t = cfg["train"]; env = os.environ; gpus = int(gpus)
t.update(
    NUM_GPUS_PER_NODE=gpus, RAY_NUM_GPUS=gpus, RAY_NUM_CPUS=int(env["CPUS"]),
    TENSOR_MODEL_PARALLEL_SIZE=min(int(t["TENSOR_MODEL_PARALLEL_SIZE"]), gpus),
    RAY_TMPDIR=env["RAY_TMPDIR"], SGLANG_URL=env["JUDGE_URL"],
    JUDGE_API_KEY=env["JUDGE_API_KEY"], JUDGE_MODEL_NAME=env["JUDGE_MODEL_NAME"],
    # settings of the run being resumed (GPU_MEMORY_UTILIZATION 0.45 OOM'd on resume)
    GPU_MEMORY_UTILIZATION="0.35", JUDGE_SEMAPHORE_SIZE="64", SAVE_FREQ="25",
)
t.pop("NNODES", None)
for kv in extra:
    k, sep, v = kv.partition("=")
    if not sep:
        sys.exit(f"bad override {kv!r}; expected KEY=VAL")
    t[k] = v
with open(dst, "w") as f:
    yaml.safe_dump(cfg, f, sort_keys=False)
print(f"config -> {dst}", {k: t[k] for k in ("NUM_GPUS_PER_NODE", "TENSOR_MODEL_PARALLEL_SIZE", "GPU_MEMORY_UTILIZATION")})
EOF

# --- train (cancel if the judge dies: the reward code would soft-fail every judge call) ---------
(cd external/TRUST && exec setsid bash run_job.sh train "$JOBCFG") &   # own process group
TRAIN_PID=$!
while kill -0 "$TRAIN_PID" 2>/dev/null; do
  if ! kill -0 "$JUDGE_PID" 2>/dev/null; then
    echo "[watchdog] judge exited; stopping training (see $JLOG)" >&2
    kill -TERM -- "-$TRAIN_PID" 2>/dev/null
    wait "$TRAIN_PID" 2>/dev/null; ray stop --force >/dev/null 2>&1 || true
    exit 1
  fi
  sleep 60 & wait $!
done
status=0; wait "$TRAIN_PID" || status=$?
echo "[$(date '+%F %T')] exit=$status, latest checkpoint $(cat "$CKPT/latest_checkpointed_iteration.txt")"
exit "$status"
