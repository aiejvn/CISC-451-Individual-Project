# CISC-451-Individual-Project

**Does Uncertainty-Aligned RL Transfer to Embodied Agents? Extending TRUST to Embodied Tool-Calling Decisions** (see `451-proposal.docx`)

## Local setup (benchmarks only, no sudo/conda; needs `uv`, `g++`, `make`)

```bash
bash scripts/setup_local.sh   # creates .venv-eai (py3.8) and .venv-alfworld (py3.10), builds EAI's PDDL planner
```

The benchmarks need separate Pythons: EAI is pinned to 3.8 by iGibson (BEHAVIOR), while ALFWorld's PDDL games need `textworld>=1.6`, which requires 3.9+. TRUST training runs on the remote only.

## Report

`report/` holds the LaTeX milestone report (IEEEtran). Build with `make -C report` (Tectonic or latexmk), or open `report/main.tex` in VS Code with LaTeX Workshop for build-on-save and a PDF tab.

## Remote setup

```bash
git clone --recurse-submodules <this repo> && cd CISC-451-Individual-Project
bash scripts/setup_remote.sh                  # all steps
bash scripts/setup_remote.sh repos alfworld   # or pick steps: repos trust alfworld eai
```

| Step | What it does | Conda env |
|---|---|---|
| `repos` | Initializes the `external/` submodules (TRUST, When2Call, ALFWorld, EAI) if not cloned recursively | – |
| `trust` | Runs `scripts/setup_trust.sh`: TRUST env, CM2 RL data, cold-start Qwen3-8B + Qwen3-4B-Thinking, local configs in `configs/trust/` | `trust` (py3.10) |
| `alfworld` | Installs text-only ALFWorld, downloads data to `data/alfworld` | `alfworld` (py3.10) |
| `eai` | Installs `eai-eval`, downloads the HF dataset to `data/eai` (`EAI_BEHAVIOR=1` also installs iGibson) | `eai` (py3.8) |

`data/`, `models/`, `outputs/`, and the generated `configs/trust/` are gitignored.

### TRUST

`setup_trust.sh` rewrites upstream's hardcoded paths into `configs/trust/*.yaml`. Labeler/judge endpoints come from the environment; regenerate configs once they're set:

```bash
export LABEL_BASE_URL=... LABEL_API_KEY=... JUDGE_URL=.../v1/chat/completions JUDGE_API_KEY=...
bash scripts/setup_trust.sh configs
conda activate trust && cd external/TRUST
bash run_job.sh train ../../configs/trust/v3_build_cm2_aug_balanced.yaml        # key-turn annotation + data
bash run_job.sh train ../../configs/trust/when2call_full_no_neg_rollout.yaml    # v2 turn-level GRPO (4 GPUs)
bash run_job.sh train ../../configs/trust/v3_train_cm2_aug_balanced_no_neg.yaml # v3 unified TRUST (8 GPUs)
```

Adjust GPU counts in `configs/trust/` to the machine. The released CM2 cold-start checkpoint (lr1e-5) differs from the unreleased one named in TRUST's config (lr1e-6).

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
