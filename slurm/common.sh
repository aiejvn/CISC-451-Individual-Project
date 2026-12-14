# Sourced by slurm/*.sbatch. Compute nodes have no internet, so everything
# (models, HF cache, wandb) runs offline against what setup already fetched.
set -euo pipefail

ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
if [ ! -f "$ROOT/scripts/setup_trust.sh" ]; then
  echo "error: submit from the repo root (or set PROJECT_ROOT); got ROOT=$ROOT" >&2
  exit 1
fi
cd "$ROOT"

SCRATCH_BASE="${SCRATCH_BASE:-/scratch/$USER/cisc451}"

# nvcc for sglang/flashinfer JIT kernels; torch itself ships its own CUDA runtime.
if type module >/dev/null 2>&1; then
  module load "cuda/${CUDA_VERSION:-12.9}" >/dev/null 2>&1 || echo "warning: module load cuda/${CUDA_VERSION:-12.9} failed" >&2
fi

export HF_HOME="${HF_HOME:-$SCRATCH_BASE/hf-cache}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export WANDB_MODE="${WANDB_MODE:-offline}"
export PYTHONUNBUFFERED=1
export ALFWORLD_DATA="$ROOT/data/alfworld"

# Node-local temp. Ray's AF_UNIX socket paths must stay under ~107 chars, so its
# dir is kept short rather than nested under $SLURM_TMPDIR.
export TMPDIR="${SLURM_TMPDIR:-${TMPDIR:-/tmp}}"
export RAY_TMPDIR="/tmp/ray_${SLURM_JOB_ID:-$$}"
export TRITON_CACHE_DIR="$TMPDIR/triton" TORCHINDUCTOR_CACHE_DIR="$TMPDIR/inductor"
mkdir -p "$RAY_TMPDIR"
# On exit (incl. scancel / time limit, which send TERM first): archive this job's logs to
# logs/runs/ on /project (outputs/ is on /scratch, purged after 60 days idle).
archive_job_logs() { [ -n "${SLURM_JOB_ID:-}" ] && bash "$ROOT/slurm/archive_logs.sh" "$SLURM_JOB_ID" >/dev/null 2>&1 || true; }
trap 'archive_job_logs; rm -rf "$RAY_TMPDIR"' EXIT
trap 'exit 143' TERM

# Slurm sets ROCR_VISIBLE_DEVICES (AMD) next to CUDA_VISIBLE_DEVICES on GPU jobs; verl
# workers raise when both are set. These are NVIDIA nodes, so drop the AMD ones.
unset ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES

# shellcheck disable=SC1091
source "$ROOT/.venv-trust/bin/activate"

# CUDA libs from the pip wheels (nvidia/*/lib) on the loader path. torch finds them via its own
# rpath, but SGLang's hybrid-mode schedulers start under LD_PRELOAD=torch_memory_saver, whose .so
# needs libcudart.so.12 from LD_LIBRARY_PATH; Alliance's cuda module doesn't set that variable.
_sp="$(python -c 'import site; print(site.getsitepackages()[0])')"
_nv="$(ls -d "$_sp"/nvidia/*/lib 2>/dev/null | paste -sd: -)"
[ -n "$_nv" ] && export LD_LIBRARY_PATH="$_nv${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
unset _sp _nv

NGPU="${SLURM_GPUS_ON_NODE:-$( (nvidia-smi -L 2>/dev/null || true) | wc -l)}"
NGPU="${NGPU##*:}"   # "h100:4" -> "4"
export NGPU

echo "[$(date '+%F %T')] job=${SLURM_JOB_ID:-local} node=$(hostname) gpus=$NGPU cpus=${SLURM_CPUS_PER_TASK:-?}"
nvidia-smi -L 2>/dev/null || true
