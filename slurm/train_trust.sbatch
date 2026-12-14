#!/bin/bash
#SBATCH --job-name=trust-train
#SBATCH --time=1-00:00:00
#SBATCH --nodes=1
#SBATCH --gpus-per-node=h100:4
#SBATCH --cpus-per-task=64
#SBATCH --mem=480G
#SBATCH --output=outputs/slurm/%x-%j.out
# Run one TRUST stage. Prefer: bash slurm/submit.sh STAGE [KEY=VAL ...]
#
#   build      v3_build_cm2_aug_balanced        key-turn labeling + data (CPU; needs labeler + judge)
#   when2call  when2call_full_no_neg_rollout    v2 turn-level GRPO (GPU)
#   v3         v3_train_cm2_aug_balanced_no_neg unified TRUST GRPO (GPU; needs judge)
#
# Writes a per-job config to outputs/trust/job_configs/ from configs/trust/<cfg>.yaml with:
#   GPU/CPU counts fitted to this allocation, Ray temp dir, endpoints, and KEY=VAL overrides.
# Endpoints come from JUDGE_URL/LABEL_BASE_URL (+ _API_KEY, _MODEL_NAME) in the environment,
# e.g. a hosted API, else from $ENDPOINT_DIR (default outputs/endpoints)/{judge,labeler}.env written by
# serve_llm.sbatch (waited for up to ENDPOINT_WAIT_MIN minutes, default 180).
# STOP_SERVERS="labeler judge" (any subset) cancels those server jobs when this stage succeeds
# (also on failure with STOP_SERVERS_ON_FAIL=1).
source "${PROJECT_ROOT:-$SLURM_SUBMIT_DIR}/slurm/common.sh"

STAGE="${1:?usage: train_trust.sbatch build|when2call|v3 [KEY=VAL ...]}"
shift
case "$STAGE" in
  build)     CFG=v3_build_cm2_aug_balanced;        NEEDS="labeler judge" ;;
  when2call) CFG=when2call_full_no_neg_rollout;    NEEDS="" ;;
  v3)        CFG=v3_train_cm2_aug_balanced_no_neg; NEEDS="judge" ;;
  *) echo "error: unknown stage '$STAGE'" >&2; exit 1 ;;
esac

# Background checkpoint writes (patched verl FSDPCheckpointManager): training continues while each
# rank's ~11 GB shard goes to Lustre; the resume tracker only advances once all ranks are done.
# Waits on a pending write log every VERL_ASYNC_CKPT_LOG_S and fail after VERL_ASYNC_CKPT_TIMEOUT_S.
export VERL_ASYNC_CKPT="${VERL_ASYNC_CKPT:-1}"
export VERL_ASYNC_CKPT_LOG_S="${VERL_ASYNC_CKPT_LOG_S:-300}" VERL_ASYNC_CKPT_TIMEOUT_S="${VERL_ASYNC_CKPT_TIMEOUT_S:-1800}"
echo "checkpoints: VERL_ASYNC_CKPT=$VERL_ASYNC_CKPT (log every ${VERL_ASYNC_CKPT_LOG_S}s, fail after ${VERL_ASYNC_CKPT_TIMEOUT_S}s)"

[ -f "configs/trust/$CFG.yaml" ] || { echo "error: configs/trust/$CFG.yaml missing (bash scripts/setup_trust.sh configs)" >&2; exit 1; }
grep -q VIRTUAL_ENV external/TRUST/scripts/train/run_v3_cm2_aug_grpo.sh \
  || { echo "error: patches/trust-env.patch not applied (bash scripts/setup_trust.sh env)" >&2; exit 1; }

# Co-scheduled judge (bash slurm/submit.sh v3 with JUDGE_GPUS=N): this is a heterogeneous job
# whose second component is the judge node, so Slurm starts judge and training together and
# the judge ends with this job. It writes its endpoint to a per-job ENDPOINT_DIR.
JUDGE_STEP_PID=""
if [ "${SLURM_HET_SIZE:-1}" -gt 1 ]; then
  [ "$STAGE" = v3 ] || { echo "error: co-scheduled judge is only wired up for v3" >&2; exit 1; }
  export ENDPOINT_DIR="$ROOT/outputs/endpoints/job_$SLURM_JOB_ID"
  mkdir -p "$ENDPOINT_DIR"
  JLOG="$ROOT/outputs/slurm/judge-$SLURM_JOB_ID.out"
  jgpus="${SLURM_GPUS_ON_NODE_HET_GROUP_1:-${JUDGE_GPUS:-2}}"; jgpus="${jgpus##*:}"
  srun --het-group=1 --nodes=1 --ntasks=1 \
    env ROLE=judge TP="$jgpus" ENDPOINT_DIR="$ENDPOINT_DIR" bash "$ROOT/slurm/serve_llm.sbatch" > "$JLOG" 2>&1 &
  JUDGE_STEP_PID=$!
  STOP_SERVERS=""   # the judge step ends with this job; never scancel it (that would cancel us)
  echo "judge: co-scheduled on ${SLURM_JOB_NODELIST_HET_GROUP_1:-het group 1}, tp=$jgpus, log $JLOG"
fi

for role in $NEEDS; do
  if [ "$role" = judge ]; then var=JUDGE_URL; else var=LABEL_BASE_URL; fi
  if [ -n "${!var:-}" ]; then echo "$role: $var from environment (${!var})"; continue; fi
  ef="${ENDPOINT_DIR:-$ROOT/outputs/endpoints}/$role.env"
  live=0
  for _ in $(seq "${ENDPOINT_WAIT_MIN:-180}"); do
    if [ "$role" = judge ] && [ -n "$JUDGE_STEP_PID" ]; then
      [ -s "$ef" ] && { live=1; break; }
      kill -0 "$JUDGE_STEP_PID" 2>/dev/null || { echo "error: co-scheduled judge exited during startup; see $JLOG" >&2; break; }
      sleep 60; continue
    fi
    # use the file only while the server job that wrote it is still running
    # `|| true`: under set -e a missing file (server still starting) must mean "wait", not exit 2
    job=$(sed -n 's/^export [A-Z]*_SERVER_JOB=//p' "$ef" 2>/dev/null || true)
    if [ -n "$job" ] && [ "$(squeue -h -j "$job" -o %T 2>/dev/null)" = RUNNING ]; then live=1; break; fi
    sleep 60
  done
  [ "$live" = 1 ] || { echo "error: no live $role endpoint ($ef); set $var or run: bash slurm/submit.sh serve" >&2; exit 1; }
  # shellcheck disable=SC1090
  source "$ef"
  echo "$role: ${!var} (from $ef)"
done

# Multi-node (e.g. NODES=2 for 8 GPUs, as upstream v3 used): Ray cluster across the
# allocation; verl connects through RAY_ADDRESS (patches/trust-env.patch).
export NNODES="${SLURM_JOB_NUM_NODES:-1}"
if [ "$NNODES" -gt 1 ]; then
  [ "$STAGE" = v3 ] || { echo "error: multi-node is only wired up for v3" >&2; exit 1; }
  OSM="$(python -c "import yaml; print(yaml.safe_load(open('configs/trust/$CFG.yaml'))['train'].get('OBJECT_STORE_MEMORY', 4294967296))")"
  source "$ROOT/slurm/ray_cluster.sh"
  start_ray_cluster "$OSM"
  # The checklist MCP server runs on the head; rollout workers on other nodes must reach it.
  export CHECKLIST_MCP_BIND_HOST=0.0.0.0 CHECKLIST_MCP_CLIENT_HOST="$RAY_HEAD"
  export CHECKLIST_MCP_RUNTIME_DIR="$ROOT/outputs/trust/mcp_runtime/$SLURM_JOB_ID"
fi

JOBCFG="$ROOT/outputs/trust/job_configs/${STAGE}_${SLURM_JOB_ID:-local}.yaml"
mkdir -p "$(dirname "$JOBCFG")"
umask 077   # job config holds the endpoint API key
python - "configs/trust/$CFG.yaml" "$JOBCFG" "$@" <<'EOF'
import os, sys, yaml

src, dst, *extra = sys.argv[1:]
cfg = yaml.safe_load(open(src))
t = cfg.setdefault("train", {})
env = os.environ
gpus = int(env.get("NGPU") or 0)
cpus = int(env.get("SLURM_CPUS_PER_TASK") or os.cpu_count())

nnodes = int(env.get("NNODES") or 1)
if gpus:  # gpus = per node
    for k, v in (("NUM_GPUS", gpus), ("NUM_GPUS_PER_NODE", gpus), ("RAY_NUM_GPUS", gpus * nnodes)):
        if k in t:
            t[k] = v
    if "TENSOR_MODEL_PARALLEL_SIZE" in t:  # keep tensor parallel inside a node
        t["TENSOR_MODEL_PARALLEL_SIZE"] = min(int(t["TENSOR_MODEL_PARALLEL_SIZE"]), gpus)
if nnodes > 1:
    t["NNODES"] = nnodes
for k in ("NUM_CPUS", "RAY_NUM_CPUS"):
    if k in t:
        t[k] = cpus
t["RAY_TMPDIR"] = env["RAY_TMPDIR"]

for key, var in [("LABEL_BASE_URL", "LABEL_BASE_URL"), ("LABEL_API_KEY", "LABEL_API_KEY"),
                 ("LABEL_MODEL_NAME", "LABEL_MODEL_NAME"), ("SGLANG_URL", "JUDGE_URL"),
                 ("JUDGE_API_KEY", "JUDGE_API_KEY"), ("JUDGE_MODEL_NAME", "JUDGE_MODEL_NAME")]:
    if env.get(var):
        t[key] = env[var]

for kv in extra:
    k, sep, v = kv.partition("=")
    if not sep:
        sys.exit(f"bad override {kv!r}; expected KEY=VAL")
    t[k] = v

with open(dst, "w") as f:
    f.write(f"# slurm/train_trust.sbatch job {env.get('SLURM_JOB_ID', 'local')} from {src}\n")
    yaml.safe_dump(cfg, f, sort_keys=False)
gpu_keys = {k: t[k] for k in ("NNODES", "NUM_GPUS", "NUM_GPUS_PER_NODE", "RAY_NUM_GPUS", "TENSOR_MODEL_PARALLEL_SIZE") if k in t}
print(f"config -> {dst}  {gpu_keys}")
EOF

# Watchdog: if a server this stage depends on dies, cancel this job instead of training on
# soft-failed rewards (the reward code treats unreachable judges as failures, not errors).
WATCH_JOBS=""
if [ -n "$JUDGE_STEP_PID" ]; then
  (
    while sleep 60; do
      kill -0 "$JUDGE_STEP_PID" 2>/dev/null && continue
      echo "[watchdog] co-scheduled judge step exited; cancelling $SLURM_JOB_ID (see $JLOG)" >&2
      scancel "$SLURM_JOB_ID"; exit 0
    done
  ) &
  WATCHDOG_PID=$!
  echo "watchdog on co-scheduled judge step (pid $JUDGE_STEP_PID)"
fi
for r in $( [ -z "$JUDGE_STEP_PID" ] && echo $NEEDS ); do
  if [ "$r" = judge ]; then WATCH_JOBS="$WATCH_JOBS ${JUDGE_SERVER_JOB:-}"; fi
  if [ "$r" = labeler ]; then WATCH_JOBS="$WATCH_JOBS ${LABEL_SERVER_JOB:-}"; fi
done
WATCH_JOBS="$(echo $WATCH_JOBS)"   # trim
if [ -n "$WATCH_JOBS" ]; then
  (
    misses=0   # require 3 consecutive misses so a transient squeue failure doesn't kill training
    while sleep 60; do
      down=""
      for j in $WATCH_JOBS; do
        [ "$(squeue -h -j "$j" -o %T 2>/dev/null)" = RUNNING ] || down="$j"
      done
      if [ -n "$down" ]; then misses=$((misses + 1)); else misses=0; fi
      if [ "$misses" -ge 3 ]; then
        echo "[watchdog] server job $down is no longer running; cancelling ${SLURM_JOB_ID:-this job}" >&2
        [ -n "${SLURM_JOB_ID:-}" ] && scancel "$SLURM_JOB_ID"
        exit 0
      fi
    done
  ) &
  WATCHDOG_PID=$!
  echo "watchdog on server jobs: $WATCH_JOBS"
fi

status=0
(cd external/TRUST && bash run_job.sh train "$JOBCFG") || status=$?
[ -n "${WATCHDOG_PID:-}" ] && kill "$WATCHDOG_PID" 2>/dev/null || true
[ "$NNODES" -gt 1 ] && { ray stop --force >/dev/null 2>&1 || true; }
if [ -n "$JUDGE_STEP_PID" ]; then   # srun forwards TERM; serve_llm.sbatch's trap stops SGLang
  echo "stopping co-scheduled judge step"
  kill -TERM "$JUDGE_STEP_PID" 2>/dev/null || true
  for _ in $(seq 60); do kill -0 "$JUDGE_STEP_PID" 2>/dev/null || break; sleep 2; done
fi

# Optional post-run check (smoke runs): the async checkpoint marker reached CHECK_CKPT_STEP and
# every global_step_* under CHECK_CKPT_DIR has all CHECK_CKPT_RANKS done markers and no *.tmp.
# A failed check makes the job fail, so an afterok-dependent job does not start.
if [ "$status" = 0 ] && [ -n "${CHECK_CKPT_STEP:-}" ]; then
  d="${CHECK_CKPT_DIR:?CHECK_CKPT_DIR must be set with CHECK_CKPT_STEP}"
  bad=0
  got="$(cat "$d/latest_checkpointed_iteration.txt" 2>/dev/null || echo none)"
  echo "ckpt check: latest_checkpointed_iteration=$got (expected $CHECK_CKPT_STEP)"
  [ "$got" = "$CHECK_CKPT_STEP" ] || bad=1
  for s in "$d"/global_step_*; do
    n="$(find "$s/actor" -maxdepth 1 -name '.async_done_rank_*' 2>/dev/null | wc -l)"
    t="$(find "$s" -name '*.tmp' 2>/dev/null | wc -l)"
    echo "ckpt check: $(basename "$s"): done markers $n/${CHECK_CKPT_RANKS:-8}, tmp files $t"
    [ "$n" = "${CHECK_CKPT_RANKS:-8}" ] && [ "$t" = 0 ] || bad=1
  done
  if [ "$bad" = 0 ]; then echo "ckpt check: OK"; else echo "ckpt check: FAILED" >&2; status=3; fi
fi

# Stop servers only on success, so a failed run can be resubmitted against the same server.
[ "$status" = 0 ] || [ "${STOP_SERVERS_ON_FAIL:-0}" = 1 ] || STOP_SERVERS=""
for role in ${STOP_SERVERS:-}; do
  if [ "$role" = judge ]; then job="${JUDGE_SERVER_JOB:-}"; else job="${LABEL_SERVER_JOB:-}"; fi
  [ -n "$job" ] && { echo "stopping $role server job $job"; scancel "$job" || true; }
done
echo "[$(date '+%F %T')] stage=$STAGE exit=$status"
exit "$status"
