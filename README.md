# CISC-451-Individual-Project

**Does Uncertainty-Aligned RL Transfer to Embodied Agents? Extending TRUST to Embodied Tool-Calling Decisions** (see `451-proposal.docx`)

## Layout

| Path | Contents |
|---|---|
| `external/` | Submodules: `TRUST`, `When2Call`, `alfworld`, `embodied-agent-interface` |
| `scripts/` | `setup_local.sh`, `setup_remote.sh`, `setup_trust.sh` |
| `report/` | LaTeX milestone report (IEEEtran) |
| `data/`, `models/`, `outputs/`, `configs/trust/` | Created by setup; gitignored |

## End-to-end setup

### 1. Clone

```bash
git clone --recurse-submodules <this repo> && cd CISC-451-Individual-Project
# already cloned without submodules: git submodule update --init
```

### 2. Local machine (benchmarks + report)

Needs `uv`, `g++`, `make`. No sudo or conda.

```bash
bash scripts/setup_local.sh            # .venv-eai (py3.8) + .venv-alfworld (py3.10), builds EAI's PDDL planner

# benchmark data
ALFWORLD_DATA=data/alfworld .venv-alfworld/bin/alfworld-download
.venv-eai/bin/hf download Inevitablevalor/EmbodiedAgentInterface --repo-type dataset --local-dir data/eai
```

The benchmarks need separate Pythons: EAI is pinned to 3.8 by iGibson (BEHAVIOR), while ALFWorld's PDDL games need `textworld>=1.6`, which requires 3.9+. iGibson itself is not installed locally, so BEHAVIOR eval runs on the remote; VirtualHome eval works locally.

Report:

```bash
# one-time: install a TeX engine (either)
curl --proto '=https' --tlsv1.2 -fsSL https://drop-sh.fullyjustified.net | sh && mv tectonic ~/.local/bin/
sudo apt install texlive-latex-extra texlive-publishers latexmk

make -C report                         # -> report/build/main.pdf
```

For live preview, install the VS Code extension **LaTeX Workshop** (`james-yu.latex-workshop`); `.vscode/settings.json` builds on save and opens the PDF in a tab.

### 3. Remote GPU machine (benchmarks + TRUST)

Needs `git`, conda/mamba, CUDA. Set `HF_TOKEN` if a download is gated.

```bash
bash scripts/setup_remote.sh                  # all steps
bash scripts/setup_remote.sh alfworld eai     # or pick steps: repos trust alfworld eai
```

| Step | What it does | Conda env |
|---|---|---|
| `repos` | Initializes the `external/` submodules | – |
| `trust` | Runs `setup_trust.sh`: env, CM2 RL data → `data/cm2`, cold-start Qwen3-8B + Qwen3-4B-Thinking → `models/`, configs → `configs/trust/` | `trust` (py3.10) |
| `alfworld` | Text-only ALFWorld, data → `data/alfworld` | `alfworld` (py3.10) |
| `eai` | `eai-eval` + PDDL planner, data → `data/eai` (`EAI_BEHAVIOR=1` also installs iGibson) | `eai` (py3.8) |

`setup_trust.sh` also runs on its own, with steps `env data models configs`.

**Clusters without conda (e.g. Alliance/Rorqual).** Use uv venvs instead; `setup_trust.sh` falls back to `.venv-trust` automatically and applies `patches/trust-env.patch` (upstream's train scripts hardcode the authors' conda path). Keep venvs, caches and HF downloads on `/scratch` and symlink them in:

```bash
export UV_CACHE_DIR=/scratch/$USER/cisc451/uv-cache UV_PYTHON_INSTALL_DIR=/scratch/$USER/cisc451/uv-python HF_HOME=/scratch/$USER/cisc451/hf-cache
for v in trust eai alfworld; do mkdir -p /scratch/$USER/cisc451/venvs/$v; ln -sfn /scratch/$USER/cisc451/venvs/$v .venv-$v; done
JOBS=8 bash scripts/setup_local.sh            # eai + alfworld venvs
bash scripts/setup_trust.sh                   # trust venv, data, models, configs
```

On a login node, cap build parallelism: the FD planner build defaults to `-j$(nproc)` and gets OOM-killed, so set `JOBS=8` (or build inside an `salloc` job). Train with `source .venv-trust/bin/activate` in place of `conda activate trust`.

### 4. Train TRUST (remote)

TRUST needs two OpenAI-compatible LLM endpoints: a key-turn **labeler** (paper: Qwen3-235B-A22B / Qwen3-30B-A3B Instruct) and a rollout **judge** (Qwen3-30B-A3B Instruct). Set them, regenerate configs, then run the three stages:

```bash
export LABEL_BASE_URL=... LABEL_API_KEY=... JUDGE_URL=.../v1/chat/completions JUDGE_API_KEY=...
bash scripts/setup_trust.sh configs           # rewrites upstream paths + endpoints into configs/trust/

conda activate trust && cd external/TRUST
bash run_job.sh train ../../configs/trust/v3_build_cm2_aug_balanced.yaml        # key-turn annotation + data
bash run_job.sh train ../../configs/trust/when2call_full_no_neg_rollout.yaml    # v2 turn-level GRPO (4 GPUs)
bash run_job.sh train ../../configs/trust/v3_train_cm2_aug_balanced_no_neg.yaml # v3 unified TRUST (8 GPUs)
```

#### On Slurm (Rorqual)

`slurm/submit.sh` submits each step with fitting resources; jobs log to `outputs/slurm/%x-%j.out`. Compute nodes are offline, so jobs use only local models and the HF cache (`slurm/common.sh` sets `HF_HUB_OFFLINE=1`, `WANDB_MODE=offline`), and the judge and labeler are served inside the cluster by SGLang, so no API keys are needed (each server generates a random key and shares it through its endpoint file).

One-time, on the login node:

```bash
bash scripts/setup_trust.sh configs
JUDGE_DIR=/scratch/$USER/cisc451/models/Qwen3-30B-A3B-Instruct-2507     bash scripts/setup_trust.sh judge    # ~61GB
LABEL_DIR=/scratch/$USER/cisc451/models/Qwen3-235B-A22B-Instruct-2507-FP8 bash scripts/setup_trust.sh labeler  # ~240GB, paper's labeler
```

Run:

```bash
bash slurm/submit.sh smoke [alfworld|eai|both]  # 1 MIG slice (3g.40gb), ~35 min: smoke run + eai-eval scoring
bash slurm/submit.sh when2call                  # v2 GRPO on 1 node x 4 H100 (needs no LLM server)
bash slurm/submit.sh pipeline                   # judge + 235B labeler -> build -> v3; servers cancelled when done
LABELER=30b bash slurm/submit.sh pipeline       # same, with Qwen3-30B-A3B as labeler too (no 235B download)

# or step by step
bash slurm/submit.sh serve judge                # Qwen3-30B-A3B judge, 2 H100   -> outputs/endpoints/judge.env
bash slurm/submit.sh serve-labeler              # Qwen3-235B-A22B FP8, 4 H100   -> outputs/endpoints/labeler.env
bash slurm/submit.sh build                      # CPU job; waits for both, labels key turns, builds data
bash slurm/submit.sh v3 LR=1e-6                 # unified TRUST on 4 H100; KEY=VAL overrides config keys
```

| Stage | Needs | Resources (default walltime) |
|---|---|---|
| `build` | labeler + judge (preflight) | CPU, 16 cores (1 day) |
| `when2call` | – | 4x H100 (1 day) |
| `v3` | judge | 4x H100 (1 day; `TIME=3-00:00:00` for up to 3 days) |
| `serve judge` / `serve-labeler` | – | 2x / 4x H100 (`SERVE_TIME`; 3 days for the judge in `pipeline`) |

| File | Role |
|---|---|
| `slurm/submit.sh` | Resources per step; `ACCOUNT` (GPU, `rrg-zhu2048`), `CPU_ACCOUNT` (`def-zhu2048`; `rrg` has no CPU allocation), `TIME`, `SERVE_TIME`, `GPUS`, `LABELER`, `SBATCH_EXTRA`, `DRY_RUN=1` |
| `slurm/common.sh` | Repo root, `cuda` module, offline HF/wandb, node-local temp + Ray dir, activates `.venv-trust` |
| `slurm/smoke.sbatch` | ALFWorld and/or EAI smoke run (`MODEL`, `EPISODES`, `TASKS`) → `outputs/smoke/<jobid>/` |
| `slurm/serve_llm.sbatch` | SGLang server; `ROLE=judge\|labeler\|both`, `SERVE_MODEL`, `SERVED_NAME`, `TP`, `SERVE_ARGS` |
| `slurm/train_trust.sbatch` | One stage; waits for live endpoint files, writes `outputs/trust/job_configs/<stage>_<jobid>.yaml` with GPU/CPU counts fitted to the allocation (TP capped at GPUs), endpoints, and overrides; `STOP_SERVERS` cancels servers afterwards |

- A hosted API instead of a local server: export `LABEL_BASE_URL`/`LABEL_API_KEY`/`LABEL_MODEL_NAME` (and/or `JUDGE_*`) before submitting and the job skips waiting. Compute nodes have no internet, so this only works for endpoints reachable from inside the cluster.
- `patches/trust-env.patch` also makes upstream's proxy bootstrap for `https` endpoints (a script on the authors' internal network) opt-in via `V3_PROXY_SETUP_URL`.
- Models must be pre-downloaded on the login node; a new `MODEL` for `smoke` needs `hf download <id>` first.
- `when2call` resumes from its last checkpoint when resubmitted (`trainer.resume_mode=auto`); check `v3` checkpoints under `outputs/trust/checkpoints/` before relying on resume there.
- `outputs/` is a symlink to `/scratch/$USER/cisc451/outputs` because checkpoints would overrun the 1TB `rrg-zhu2048` project quota; `/scratch` is purged after 60 days without access, so copy keepers to `/project` or `/nearline`.

Notes:
- GPU counts are upstream's; `slurm/train_trust.sbatch` fits them per job. Otherwise edit `NUM_GPUS`, `NUM_GPUS_PER_NODE`, `RAY_NUM_GPUS`, `TENSOR_MODEL_PARALLEL_SIZE` in `configs/trust/` to fit the machine.
- The released CM2 cold-start checkpoint (lr1e-5) differs from the unreleased one named in TRUST's config (lr1e-6).
- TRUST ships no evaluation code; ALFWorld/EAI evaluation is part of this project.

---

## Proposal brainstorm notes

Potential Proposals:

## Extending CoDial (lowest risk, lab already owns the moving parts: schema -> heterogeneous graph -> Colang, CoDial_free/structured, human-feedback loop, ACL 2026):
    - Feedback-loop scaling: LLM-as-critic vs human corrections, measured as a cost-to-accuracy curve across 3 domains. Question: how many corrections to reach CoDial_structured quality, and where does the curve flatten? Cheap, uses the existing harness, publishes as a short paper.
    - Unseen-schema transfer + disambiguation: hold out an entire domain, feed it a new schema cold, and add a clarifying-question stage when a user request maps to 2+ flows. This is the multi-domain legal intake gap, and "new tasks" is literally the ask.
    - Generator faithfulness: does the LLM writing the Colang actually condition on graph structure, or is it pattern-matching schema strings? Perturb edges, permute node labels, ablate prompt sections, measure behavior drift.
**CoDial for agents: retarget from dialogue schemas to tool/API schemas, i.e. Colang guardrails for tool-calling.**
    - Dr. Tian says this idea is safest
    - Benchmarking CoDial like a LLM, check for issues
    - Make it better/extend it, or make benchmark more robust
    - We really need to read dthis paper... lol...
    - Changing standalone LLM to Agent is alraedy a contribution, we can get more
    - Most people are doing benchmarking (even in class)
        - e.g. agentic workflow in github analysis, extending text-to-sql for agents/data agents, collecting new data/analyzing data, using agents for encoding, labelling, automatic analysis, new insights, multimodality extensions, long horizon extensions, reasoning & explainability, reducing hallucinations
        - take inspiration from papers already presented

        1. look at papers, identify interesting dimensions
        2. look at my own applications (daily tools, tacit knowledge, personal needs), use tools to improve workflow, start with my own requirements
        3. find problems in other people's current ongoing work

## Pretraining-side:
    - Seed-variance-aware speedrun ablation: take a few nanoGPT speedrun optimizations and re-run with n>=5 seeds at fixed budget, report effect sizes with CIs. My guess is a chunk of the "gains" are noise, and proving that is a real contribution you can finish on one GPU.
    - One-variable scale test (tokenizer, or dedup ratio, or data order) at ~10M params, 3 seeds. Question: does the effect survive small scale, or is it a big-model artifact?
    - Depth-recurrent vs deep at matched FLOPs: best pretraining cred, worst compute risk. Only if you have a real GPU budget.
**Tokenizer-free LLMs proven scalabe via NanoGPT (or smth similar)**

## Mech interp that fits 6 months part-time:
    - SAE feature transfer across fine-tunes: train SAEs on a small base model (Pythia-160m class), compare against instruction-tuned and LoRA-legal variants. Do features persist, rotate, or get reweighted? Single-GPU scale, genuinely open question.
    - Abstention/uncertainty direction in a post-trained legal LLM: find a linear direction, steer it, measure whether abstention on unanswerable legal QA improves without tanking accuracy. Small, safety-flavored, directly relevant to CAL.
**Replication + seed variance of a headline interp claim (induction-head necessity, some published circuit). Low novelty, near-zero risk of not finishing, legitimately useful to the field.**
    - Anthropic Jacobians (https://github.com/anthropics/jacobian-lens) + next steps + address criticism

## New Benchmark: Needs to be Domain-Niche
    - Benchmarks are very crowded
    - Spend time checking what is and isn't covered
    - We must know task very well
    - e.g. Code translation benchmark, new and novel benchmark
