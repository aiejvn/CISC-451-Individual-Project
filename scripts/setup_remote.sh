#!/usr/bin/env bash
# Bootstrap this project on a remote GPU machine.
#
#   git clone <this repo> && cd CISC-451-Individual-Project
#   bash scripts/setup_remote.sh            # everything
#   bash scripts/setup_remote.sh repos      # just clone external repos
#
# Steps (run individually by name): repos trust alfworld eai
# Needs: git, conda (or mamba), CUDA driver. Set HF_TOKEN if models are gated.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
EXT="$ROOT/external"
DATA="$ROOT/data"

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

step_trust() {  # env, CM2 data, cold-start + Qwen3-4B models, local configs
  bash "$ROOT/scripts/setup_trust.sh"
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
  pip install -U "huggingface_hub[cli]" cmake
  # Fast Downward planner for transition_modeling eval
  (cd "$EXT/embodied-agent-interface/src/virtualhome_eval/simulation/evolving_graph/pddlgym_planners/FD" \
    && CMAKE_POLICY_VERSION_MINIMUM=3.5 python build.py release -j"$(nproc)")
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


steps=("$@")
[ ${#steps[@]} -eq 0 ] && steps=(repos trust alfworld eai)
for s in "${steps[@]}"; do "step_$s"; done

log "Done. Next: set label/judge endpoints, then: bash scripts/setup_trust.sh configs"
echo "ALFWorld data: export ALFWORLD_DATA=$DATA/alfworld"
