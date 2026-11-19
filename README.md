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

Notes:
- GPU counts are upstream's; edit `NUM_GPUS`, `NUM_GPUS_PER_NODE`, `RAY_NUM_GPUS`, `TENSOR_MODEL_PARALLEL_SIZE` in `configs/trust/` to fit the machine.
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
