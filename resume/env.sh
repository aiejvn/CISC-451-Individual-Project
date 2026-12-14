# Sourced by resume/*.sh and resume/*.sbatch: offline runtime for the TRUST venv.
set -euo pipefail

ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
[ -d "$ROOT/external/TRUST" ] || { echo "error: run from the repo root (or set PROJECT_ROOT); got $ROOT" >&2; exit 1; }
cd "$ROOT"

if type module >/dev/null 2>&1; then   # nvcc for sglang/flashinfer JIT
  module load "cuda/${CUDA_VERSION:-12.9}" >/dev/null 2>&1 || echo "warning: module load cuda failed" >&2
fi

export HF_HOME="${HF_HOME:-/scratch/$USER/cisc451/hf-cache}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export WANDB_MODE="${WANDB_MODE:-offline}" PYTHONUNBUFFERED=1
export TMPDIR="${SLURM_TMPDIR:-${TMPDIR:-/tmp}}"
export RAY_TMPDIR="/tmp/ray_${SLURM_JOB_ID:-$$}"   # Ray socket paths must stay < ~107 chars
export TRITON_CACHE_DIR="$TMPDIR/triton" TORCHINDUCTOR_CACHE_DIR="$TMPDIR/inductor"
mkdir -p "$RAY_TMPDIR" outputs/slurm
unset ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES   # verl workers refuse to start with these set

# shellcheck disable=SC1091
source "$ROOT/.venv-trust/bin/activate"
# pip CUDA libs on the loader path (torch_memory_saver needs libcudart via LD_LIBRARY_PATH)
_sp="$(python -c 'import site; print(site.getsitepackages()[0])')"
_nv="$(ls -d "$_sp"/nvidia/*/lib 2>/dev/null | paste -sd: -)"
[ -n "$_nv" ] && export LD_LIBRARY_PATH="$_nv${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
unset _sp _nv

count_gpus() {  # visible GPUs (nvidia-smi -L ignores CUDA_VISIBLE_DEVICES)
  if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then tr ',' '\n' <<< "$CUDA_VISIBLE_DEVICES" | grep -c .
  else (nvidia-smi -L 2>/dev/null || true) | grep -c '^GPU ' || true; fi
}
