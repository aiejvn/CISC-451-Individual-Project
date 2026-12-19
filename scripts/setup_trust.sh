#!/usr/bin/env bash
# Set up TRUST training on a GPU machine (needs CUDA; uses conda if present, else a uv venv .venv-trust).
#
#   bash scripts/setup_trust.sh                  # env data models configs
#   bash scripts/setup_trust.sh configs          # just regenerate configs
#   JUDGE_DIR=/scratch/$USER/... bash scripts/setup_trust.sh judge     # optional, for slurm/serve_llm.sbatch
#   LABEL_DIR=/scratch/$USER/... bash scripts/setup_trust.sh labeler   # optional, 235B FP8 labeler
#
# Endpoints for the key-turn labeler and rollout judge are read from the
# environment when generating configs (otherwise placeholders stay in):
#   LABEL_BASE_URL  LABEL_API_KEY  LABEL_MODEL_NAME
#   JUDGE_URL       JUDGE_API_KEY  JUDGE_MODEL_NAME   (JUDGE_URL = .../v1/chat/completions)
#
# Then train with:
#   conda activate trust (or: source .venv-trust/bin/activate) && cd external/TRUST
#   bash run_job.sh train ../../configs/trust/v3_build_cm2_aug_balanced.yaml
#   bash run_job.sh train ../../configs/trust/when2call_full_no_neg_rollout.yaml
#   bash run_job.sh train ../../configs/trust/v3_train_cm2_aug_balanced_no_neg.yaml
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TRUST="$ROOT/external/TRUST"
DATA="$ROOT/data"
MODELS="${MODELS_DIR:-$ROOT/models}"
OUT="${TRUST_OUTPUT_ROOT:-$ROOT/outputs/trust}"
CFG_OUT="$ROOT/configs/trust"

# CM2 (namezz/checklist collection): RL data + Qwen3-8B cold-start SFT checkpoint.
# NOTE: TRUST's config names an lr1e-6/bs4 cold-start checkpoint that isn't public;
# the released one is lr1e-5/gpu4/bs2. We use the released one.
CM2_DATASET=namezz/Checklist
COLD_START=namezz/cold-start-qwen-8b-base-inittag-keepthink-lr1e-5-gpu4-bs2-ga8-ep2-wr0.1-cut12000
WHEN2CALL_MODEL=Qwen/Qwen3-4B-Thinking-2507   # base model of the v2 When2Call config
JUDGE_MODEL=Qwen/Qwen3-30B-A3B-Instruct-2507 # rollout judge (+ the paper's smaller labeler)
LABEL_MODEL=Qwen/Qwen3-235B-A22B-Instruct-2507-FP8  # paper's key-turn labeler; FP8 fits 4x H100

log() { printf '\n\033[1;34m==> %s\033[0m\n' "$*"; }

# conda env "trust" if conda exists; otherwise a uv venv (e.g. Alliance clusters, where conda is discouraged).
if command -v conda >/dev/null; then
  USE_CONDA=1
  if command -v mamba >/dev/null; then CONDA=mamba; else CONDA=conda; fi
  eval "$(conda shell.bash hook)"
else
  USE_CONDA=0
  VENV="${TRUST_VENV:-$ROOT/.venv-trust}"
fi

activate_trust() {
  if [ "$USE_CONDA" = 1 ]; then
    if ! conda env list | awk '{print $1}' | grep -qx trust; then
      $CONDA create -y -n trust python=3.10
    fi
    conda activate trust
  else
    [ -x "$VENV/bin/python" ] || uv venv -q --python 3.10 "$VENV"
    # shellcheck disable=SC1091
    source "$VENV/bin/activate"
  fi
}

pip_install() {
  if [ "$USE_CONDA" = 1 ]; then pip install "$@"; else uv pip install "$@"; fi
}

# Upstream training scripts hardcode the authors' conda path; make them venv-aware.
patch_trust() {
  local p="$ROOT/patches/trust-env.patch"
  if git -C "$TRUST" apply --check "$p" 2>/dev/null; then
    git -C "$TRUST" apply "$p" && echo "  applied patches/trust-env.patch"
  elif git -C "$TRUST" apply --reverse --check "$p" 2>/dev/null; then
    echo "  patches/trust-env.patch already applied"
  else
    echo "  WARNING: patches/trust-env.patch does not apply cleanly" >&2
  fi
}

step_env() {
  log "TRUST env (python 3.10; $([ "$USE_CONDA" = 1 ] && echo 'conda: trust' || echo "venv: $VENV"))"
  git -C "$ROOT" submodule update --init external/TRUST
  patch_trust
  activate_trust
  (cd "$TRUST" && pip_install -r requirements.txt)
  pip_install "huggingface_hub[cli]>=0.34,<1.0"  # transformers 4.57 needs hub<1.0
  # Missing from TRUST's requirements.txt but imported on the v3 path (verl agent loop, MCP tools)
  pip_install cachetools "fastmcp<3"
  # ALFWorld in this env too, for src/smoke_trust_embodied.py (additive; no pins change)
  if [ -f "$ROOT/external/alfworld/setup.py" ] || [ -f "$ROOT/external/alfworld/pyproject.toml" ]; then
    pip_install -e "$ROOT/external/alfworld"
  else
    log "skip ALFWorld (submodule not checked out)"
  fi
}

step_data() {
  log "CM2 RL data -> $DATA/cm2"
  activate_trust
  hf download "$CM2_DATASET" --repo-type dataset --local-dir "$DATA/cm2" \
    --include "rl/checklist_annotated_rl_selected_by_stats_forverl_train.parquet" \
              "rl/checklist_annotated_rl_selected_by_stats_forverl_val.parquet" \
              "rl/checklist_annotated_rl_selected_by_stats_forverl.json"
}

step_models() {
  log "Models -> $MODELS (~16GB cold-start + ~8GB Qwen3-4B)"
  activate_trust
  hf download "$COLD_START" --local-dir "$MODELS/cold-start-qwen3-8b"
  hf download "$WHEN2CALL_MODEL" --local-dir "$MODELS/$(basename "$WHEN2CALL_MODEL")"
}

# Models served in-cluster by slurm/serve_llm.sbatch; not in the default steps.
# Set JUDGE_DIR / LABEL_DIR to store them elsewhere (e.g. /scratch); they are symlinked into $MODELS.
fetch_model() {  # fetch_model <hf id> [dir]
  local dst="$MODELS/$(basename "$1")" dir="${2:-}"
  log "$1 -> ${dir:-$dst}"
  activate_trust
  if [ -n "$dir" ]; then
    hf download "$1" --local-dir "$dir"
    ln -sfn "$dir" "$dst"
  else
    hf download "$1" --local-dir "$dst"
  fi
}
step_judge()   { fetch_model "$JUDGE_MODEL" "${JUDGE_DIR:-}"; }   # ~61GB
step_labeler() { fetch_model "$LABEL_MODEL" "${LABEL_DIR:-}"; }   # ~240GB

step_configs() {
  log "Writing local configs -> $CFG_OUT"
  activate_trust
  mkdir -p "$CFG_OUT" "$OUT"
  ROOT="$ROOT" TRUST="$TRUST" DATA="$DATA" MODELS="$MODELS" OUT="$OUT" CFG_OUT="$CFG_OUT" \
  WHEN2CALL_MODEL="$WHEN2CALL_MODEL" python - <<'EOF'
import os, glob, yaml

env = os.environ
# Upstream path prefix -> local path. Longest prefixes first.
prefixes = [
    ("/formal_version_open/", env["TRUST"] + "/"),
    ("formal_version_open/", env["TRUST"] + "/"),
    ("/data/cm2_data_opensource/", env["DATA"] + "/cm2/"),
    ("/uq2as_formal", env["OUT"]),
]
overrides = {
    "MODEL": f'{env["MODELS"]}/{env["WHEN2CALL_MODEL"].split("/")[-1]}',
    "MODEL_PATH": f'{env["MODELS"]}/cold-start-qwen3-8b',
    "TRAIN_OUTPUT_ROOT": env["OUT"],   # empty in the upstream build config
    "RAY_TMPDIR": "/tmp/trust_ray",
}
# Endpoint settings are only overridden when set in the environment.
for key, var in [("LABEL_BASE_URL", "LABEL_BASE_URL"), ("LABEL_API_KEY", "LABEL_API_KEY"),
                 ("LABEL_MODEL_NAME", "LABEL_MODEL_NAME"), ("SGLANG_URL", "JUDGE_URL"),
                 ("JUDGE_API_KEY", "JUDGE_API_KEY"), ("JUDGE_MODEL_NAME", "JUDGE_MODEL_NAME")]:
    if env.get(var):
        overrides[key] = env[var]

def localize(v):
    if isinstance(v, str):
        for old, new in prefixes:
            if v.startswith(old):
                return new + v[len(old):]
    return v

for src in sorted(glob.glob(f'{env["TRUST"]}/configs/train/*.yaml')):
    cfg = yaml.safe_load(open(src))
    for section in ("train", "data", "paths"):
        block = cfg.get(section) or {}
        for k, v in block.items():
            block[k] = overrides[k] if k in overrides else localize(v)
    cfg.setdefault("paths", {})
    cfg["paths"]["output_root"] = env["OUT"]
    cfg["paths"]["log_root"] = f'{env["OUT"]}/logs'
    cfg.setdefault("env", {}).setdefault("vars", {})["CONDA_ENV_TRAIN"] = "trust"
    dst = f'{env["CFG_OUT"]}/{os.path.basename(src)}'
    with open(dst, "w") as f:
        f.write(f"# Generated by scripts/setup_trust.sh from external/TRUST/configs/train/{os.path.basename(src)}\n")
        yaml.safe_dump(cfg, f, sort_keys=False)
    leftovers = [k for s in ("train", "data") for k, v in (cfg.get(s) or {}).items()
                 if isinstance(v, str) and ("YOUR_" in v or v.startswith(("/uq2as", "/data/cm2", "/models/")))]
    print(f"  {dst}" + (f"   (still placeholder: {', '.join(leftovers)})" if leftovers else ""))
EOF
}

steps=("$@")
[ ${#steps[@]} -eq 0 ] && steps=(env data models configs)
for s in "${steps[@]}"; do "step_$s"; done

log "Done. GPU counts in configs are upstream's (When2Call: 4, unified v3: 8 with TP=8);"
echo "    edit NUM_GPUS / NUM_GPUS_PER_NODE / RAY_NUM_GPUS / TENSOR_MODEL_PARALLEL_SIZE in configs/trust/ to match this machine."
