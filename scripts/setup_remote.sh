#!/usr/bin/env bash
# Bootstrap this project on a remote GPU machine.
#
#   git clone <this repo> && cd CISC-451-Individual-Project
#   bash scripts/setup_remote.sh            # everything
#   bash scripts/setup_remote.sh repos      # just clone external repos
#
# Steps (run individually by name): repos trust alfworld eai models
# Needs: git, conda (or mamba), CUDA driver. Set HF_TOKEN if models are gated.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
EXT="$ROOT/external"
DATA="$ROOT/data"
MODELS="${MODELS_DIR:-$ROOT/models}"
BASE_MODEL="${BASE_MODEL:-Qwen/Qwen3-8B}"

log() { printf '\n\033[1;34m==> %s\033[0m\n' "$*"; }

if command -v mamba >/dev/null; then CONDA=mamba; else CONDA=conda; fi
eval "$(conda shell.bash hook)"

make_env() {  # make_env <name> <python version>
  if ! conda env list | awk '{print $1}' | grep -qx "$1"; then
    $CONDA create -y -n "$1" "python=$2"
  fi
  conda activate "$1"
}

step_repos() {
  log "Fetching external repos (git submodules at pinned commits)"
  git -C "$ROOT" submodule update --init
  git -C "$ROOT" submodule status
}

step_trust() {
  log "TRUST training env (python 3.10, conda env: trust)"
  make_env trust 3.10
  (cd "$EXT/TRUST" && pip install -r requirements.txt)
  conda deactivate
}

step_alfworld() {
  log "ALFWorld (text-only) env + data (conda env: alfworld)"
  make_env alfworld 3.10
  pip install -e "$EXT/alfworld"
  export ALFWORLD_DATA="$DATA/alfworld"
  mkdir -p "$ALFWORLD_DATA"
  alfworld-download
  conda deactivate
}

step_eai() {
  log "Embodied Agent Interface env + data (python 3.8, conda env: eai)"
  make_env eai 3.8
  pip install -e "$EXT/embodied-agent-interface"
  pip install -U "huggingface_hub[cli]"
  hf download Inevitablevalor/EmbodiedAgentInterface --repo-type dataset \
    --local-dir "$DATA/eai"
  # BEHAVIOR evaluation additionally needs iGibson; opt in with EAI_BEHAVIOR=1.
  if [ "${EAI_BEHAVIOR:-0}" = 1 ]; then
    $CONDA install -y cmake
    (cd "$EXT/embodied-agent-interface" && python -m behavior_eval.utils.install_igibson_utils \
      && python -m behavior_eval.utils.download_utils)
  fi
  conda deactivate
}

step_models() {
  log "Downloading base model $BASE_MODEL"
  conda activate trust
  pip install -U "huggingface_hub[cli]"
  hf download "$BASE_MODEL" --local-dir "$MODELS/$(basename "$BASE_MODEL")"
  conda deactivate
}

steps=("$@")
[ ${#steps[@]} -eq 0 ] && steps=(repos trust alfworld eai models)
for s in "${steps[@]}"; do "step_$s"; done

log "Done. Next: fill in TRUST placeholders in external/TRUST/configs/train/ (see its README)."
echo "ALFWorld data: export ALFWORLD_DATA=$DATA/alfworld"
