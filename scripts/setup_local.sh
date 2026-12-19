#!/usr/bin/env bash
# Local (no-sudo, no-conda) benchmark envs using uv. TRUST training is remote-only.
#
#   bash scripts/setup_local.sh            # eai + alfworld
#   bash scripts/setup_local.sh eai        # just one
#   JOBS=8 bash scripts/setup_local.sh     # cap FD build parallelism (login nodes OOM at -j$(nproc))
#
# Two envs because the benchmarks can't share a Python:
#   .venv-eai       py3.8   EAI (pinned to 3.8 by iGibson/BEHAVIOR, the most fragile dep)
#   .venv-alfworld  py3.10  ALFWorld (textworld>=1.6's PDDL backend needs py>=3.9)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
EXT="$ROOT/external"
FD="$EXT/embodied-agent-interface/src/virtualhome_eval/simulation/evolving_graph/pddlgym_planners/FD"

log() { printf '\n\033[1;34m==> %s\033[0m\n' "$*"; }

step_eai() {
  log "EAI env (.venv-eai, python 3.8)"
  uv venv -q --allow-existing --python 3.8 "$ROOT/.venv-eai"
  uv pip install -q --python "$ROOT/.venv-eai" -e "$EXT/embodied-agent-interface" cmake "huggingface_hub[cli]"

  log "Building Fast Downward planner (needed for transition_modeling)"
  # EAI records FD as a gitlink with no .gitmodules entry, so the folder arrives empty: fetch the pinned commit.
  if [ ! -f "$FD/build.py" ]; then
    rmdir "$FD" 2>/dev/null || true
    git clone -q https://github.com/aibasel/downward.git "$FD"
    git -C "$FD" checkout -q "$(git -C "$EXT/embodied-agent-interface" ls-tree HEAD "${FD#$EXT/embodied-agent-interface/}" | awk '{print $3}')"
  fi
  # pip's cmake is too new for FD's minimum-version declaration; the policy override allows it.
  (cd "$FD" && PATH="$ROOT/.venv-eai/bin:$PATH" CMAKE_POLICY_VERSION_MINIMUM=3.5 \
    "$ROOT/.venv-eai/bin/python" build.py release -j"${JOBS:-$(nproc)}")
  (cd "$EXT/embodied-agent-interface" && "$ROOT/.venv-eai/bin/python" examples/pddl_tester.py | tail -1)
}

step_alfworld() {
  log "ALFWorld env (.venv-alfworld, python 3.10, text-only)"
  uv venv -q --allow-existing --python 3.10 "$ROOT/.venv-alfworld"
  uv pip install -q --python "$ROOT/.venv-alfworld" -e "$EXT/alfworld"
  "$ROOT/.venv-alfworld/bin/python" -c "import alfworld.agents.environment; print('alfworld ok')"
}

git -C "$ROOT" submodule update --init external/alfworld external/embodied-agent-interface  # not TRUST: it carries local patches
steps=("$@")
[ ${#steps[@]} -eq 0 ] && steps=(eai alfworld)
for s in "${steps[@]}"; do "step_$s"; done
