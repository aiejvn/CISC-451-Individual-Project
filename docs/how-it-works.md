# How the TRUST reproduction setup works (0 → 100)

A walkthrough of the whole stack, from the research question down to what happens on the GPUs in each training step. Written 2026-11-20 while the first full run (build → v3 on 2 nodes) was in progress on Rorqual.

Parts I only skimmed in the code are marked as such.

---

## Level 0: The research question

LLM agents keep making one decision: **what to do next.** TRUST frames it as four options:

| | Action | When it's right |
|---|---|---|
| **A** | direct_answer | the answer is already known from context or general knowledge |
| **B** | tool_call | a tool is needed and every required input is available |
| **C** | request_for_info | something is missing that only the user can provide |
| **D** | cannot_answer | no tool or follow-up question would solve it |

TRUST trains the model to make that choice well, and also to be **uncertain when it should be**. This project asks whether that transfers to embodied agents (ALFWorld, EAI), where "tools" are robot or household actions. Step one is reproducing TRUST itself.

## Level 10: How TRUST measures uncertainty

At a decision point, TRUST reads off the model's log-probability for each of the four options, converts them to a probability distribution, and computes its perplexity, which ranges from 1 to 4 ([src/uq/ppl.py](../external/TRUST/src/uq/ppl.py)):

```
p = softmax(logP(A), logP(B), logP(C), logP(D))
PPL = exp(entropy(p))        1 = certain (one option dominates), 4 = uniform
UQ  = (PPL - 1) / 3          normalized to [0, 1]
```

Training rewards the model when it's confident and right, and uncertain when the situation really is ambiguous. That's the "uncertainty-aligned" part. The smoke runner ([src/smoke_trust_embodied.py](../src/smoke_trust_embodied.py)) computes exactly these numbers (`uq_option`, `uq_chosen`) on ALFWorld and EAI.

## Level 20: The three models and their jobs

| Model | Role | Runs |
|---|---|---|
| **Qwen3-8B cold-start** (`models/cold-start-qwen3-8b`) | The **policy**, the model being trained. Already fine-tuned on CM2 tool-use data, so it knows the output format. | inside the v3 job, on 8 GPUs |
| **Qwen3-235B-A22B, FP8** | The **labeler**: decides once, before training, the correct A/B/C/D at key turns of each training conversation | its own server job, 4 GPUs, labeling only |
| **Qwen3-30B-A3B** | The **judge**: scores rollouts during training. It also appears to **play the tools**: the checklist MCP server defaults to sending tool calls to this model at temperature 0.6, so tool outputs are probably simulated by it (skimmed, not verified line by line). | its own server job, 2 GPUs |

"A22B" and "A3B" mean they're **mixture-of-experts** models: 235B parameters in total, but only 22B used per token. That's why a 235B model can serve fast enough. FP8 halves the memory compared with bf16 (~236GB instead of ~470GB), so it fits on one node of 4 H100s (320GB).

## Level 30: The data

- **CM2** (8,129 training conversations, `data/cm2/rl/`): multi-turn tool-use dialogues with *checklists*, meaning lists of things a correct trajectory must do, each tied to evidence. They come **without** A/B/C/D labels.
- **The build job** creates the labels:
  1. converts When2Call to parquet (prepared, but v3 doesn't mix it in: `--include-when2call-value 0`);
  2. sends every CM2 conversation to the 235B labeler, 16 at a time. The labeler picks the decision-critical turns and assigns the correct action plus the correct response (the actual tool call for B, the clarifying question for C, the answer for A, the refusal for D). Prompt: [label_cm2_trajectory_when2call.py:19](../external/TRUST/src/v3/train/labeling/label_cm2_trajectory_when2call.py#L19);
  3. balances ([build_mixed_dataset.py:125](../external/TRUST/src/v3/train/datasets/build_mixed_dataset.py#L125)): each conversation is filed under the rarest action among its labels, and the A and B groups are cut down to the size of the smallest group, while C and D are kept whole. This stops the policy scoring well by always picking B.
- Early label counts in the first run (~650 conversations): A=178, B=821, C=150, D=136.
- **When2Call** (9,000 examples, bundled in TRUST): NVIDIA's dataset for when to call a tool. Used by the separate v2 stage, not by v3.
- TRUST also bundles a 64-row labeled sample (`external/TRUST/data/mixed/mixed_v3_val.parquet`), useful for checking that our labels look like theirs.

## Level 40: What one training step does (GRPO)

v3 uses **GRPO** (Group Relative Policy Optimization). One step:

```
1. take 8 conversations from the balanced data
2. ROLLOUT: the policy continues each one 16 times (sampled)  -> 128 trajectories
   - multi-turn: model speaks -> calls a tool -> MCP server returns a result -> model continues
3. SCORE: each trajectory gets a reward
   - did it pick the labeled action at the key turn, does the response match,
     do the checklist items pass (the 30B judge decides), plus an uncertainty term
4. ADVANTAGE: compare each trajectory to its 15 siblings
   advantage = (reward - mean of its group) / std of its group
5. UPDATE: raise the probability of above-average trajectories, lower below-average ones,
   with a KL penalty (0.001) keeping it close to the reference model
```

Step 4 is GRPO's trick. PPO, the standard method, trains a separate **critic** network to estimate how good a state is. GRPO skips the critic and uses the 16 siblings as the baseline: "was this better than your other attempts at the same prompt?" That saves a whole model's worth of memory and compute.

Not verified line by line: the exact weights of each reward term. The reward combines decision, response, checklist and uncertainty terms, and the format term `r_fmt` is turned off by default (`REWARD_DROP_COMPONENTS=r_fmt`).

Training length, from the upstream config ([v3_train_cm2_aug_balanced_no_neg.yaml](../external/TRUST/configs/train/v3_train_cm2_aug_balanced_no_neg.yaml)): 1 epoch over the balanced set, 8 prompts per step, so steps ≈ balanced-set size ÷ 8. One optimizer update per step: the mini-batch is the full train batch ([run_v3_cm2_aug_grpo.sh:581](../external/TRUST/scripts/train/run_v3_cm2_aug_grpo.sh#L581)).

## Level 50: Two engines on the same GPUs (verl)

**verl** is the RL framework TRUST is built on (a vendored copy lives in `external/TRUST/third_party/verl_v0.6.1_checklist`). Each step has two phases that need different software:

| Phase | Engine | How the model is split | Setting |
|---|---|---|---|
| Rollout (generate 128 trajectories) | **SGLang**: an inference engine with paged KV cache and batching | **Tensor parallel**: each layer's matrices are split across TP GPUs, which combine partial results at every layer, for every generated token | `TENSOR_MODEL_PARALLEL_SIZE` → `actor_rollout_ref.rollout.tensor_model_parallel_size` |
| Training (log-probs, loss, update) | **FSDP** | **Sharded data parallel across all GPUs**: each GPU stores 1/N of the weights, gradients and optimizer state, gathers a layer's full weights just before using it, and works on its own slice of the 128 trajectories | `n_gpus_per_node` × `nnodes` |

They share the same GPUs. SGLang may use 55% of each GPU's memory (`GPU_MEMORY_UTILIZATION: 0.55`); FSDP's state is moved to CPU memory between phases (`ACTOR_PARAM_OFFLOAD`, `ACTOR_OPTIMIZER_OFFLOAD`, `REF_PARAM_OFFLOAD`). After each update, the new weights are copied from FSDP's layout into SGLang's. That's verl's "hybrid engine".

### Our tensor-parallel layout

```
Upstream: 1 machine, 8 GPUs, TP=8
  rollout:  [ one SGLang engine spread over GPUs 0-7 ]      every GPU works on every request
  training: FSDP over all 8 GPUs

Ours, NODES=2: 2 nodes x 4 GPUs, TP=4
  rollout:  node A [ engine 1: GPUs 0-3 ]   node B [ engine 2: GPUs 0-3 ]
            two engines, each taking half the requests
  training: FSDP over all 8 GPUs across both nodes

Ours, 1 node: 4 GPUs, TP=4
  rollout:  [ one engine: GPUs 0-3 ]
  training: FSDP over 4 GPUs
```

**Why TP stops at 4 (one node):** tensor parallelism makes the GPUs exchange partial results at every layer for every generated token. Inside a node that goes over NVLink (fast); across nodes it would go over InfiniBand, which has much higher latency, so generation would stall on the network. FSDP is fine across nodes because it communicates once per layer per training pass.

**What it changes:** not the algorithm or hyperparameters. The global batch is still 8 × 16 = 128 trajectories per step, and outputs match up to floating-point differences. Per GPU, the micro-batch is 1, so each GPU accumulates gradients over 128 ÷ (number of GPUs) micro-steps: 16 with 8 GPUs, 32 with 4.

**Tuning idea:** for an 8B model (~16GB in bf16), TP=4 is more splitting than memory requires. TP=2 would give four SGLang engines on 8 GPUs instead of two, which usually speeds up multi-turn rollouts with many small concurrent requests. It's purely a speed setting: `bash slurm/submit.sh v3 TENSOR_MODEL_PARALLEL_SIZE=2`.

## Level 60: How work spreads across machines (Ray, NCCL)

- **Ray** schedules the work: it starts worker processes on each node and assigns them GPUs. [slurm/ray_cluster.sh](../slurm/ray_cluster.sh) runs one `ray start` per node via `srun`. The first node is the head; the other joins it.
- **NCCL** moves the tensors: the all-gathers and reduce-scatters FSDP needs, over NVLink inside a node and InfiniBand between nodes. A 2-node test job verified this before the real run (`all_reduce` returned the expected 3.0 on both nodes).
- **Our patch to verl** ([main_ppo.py](../external/TRUST/third_party/verl_v0.6.1_checklist/verl/trainer/main_ppo.py), in the Ray init block of `run_ppo`): upstream assumed one machine and passed Ray settings (`num_cpus`, `num_gpus`, `_temp_dir`, `object_store_memory`) that only apply when Ray starts its own local cluster. When `RAY_ADDRESS` is set, we connect to our cluster instead, drop those settings, and forward the driver's environment to every worker. Without that, workers on the second node wouldn't know the judge URL or that they're offline.
- The checklist **MCP server** runs on the head node. For 2-node runs it listens on all interfaces (`CHECKLIST_MCP_BIND_HOST=0.0.0.0`) and its runtime files go to a shared directory, so workers on the second node can reach it.

## Level 70: How the servers find each other

There's no internet and no fixed addresses, since Slurm assigns nodes at random. So:

```
serve_llm.sbatch: start SGLang -> poll /v1/models until it answers
                  -> write outputs/endpoints/judge.env:  JUDGE_URL=http://rg21801:35669/...
                                                         JUDGE_API_KEY=<random>
                                                         JUDGE_SERVER_JOB=27265797
train_trust.sbatch: wait until the file exists AND that server job is still running
                    -> source it -> write the endpoints into a per-job copy of the config
                       (outputs/trust/job_configs/<stage>_<jobid>.yaml, owner-only: it holds the key)
```

The file works like a tiny service registry:
- `ROLE=judge` writes `judge.env`, `ROLE=labeler` writes `labeler.env`, `ROLE=both` writes both.
- The job-ID check protects against stale files from servers that died.
- Each server deletes only its own file when it exits (including on Slurm's SIGTERM at the time limit), so a replacement server's file survives.
- No API key is needed from you: each server generates a random one and shares it only through its file.
- A hosted API would also work (export `LABEL_BASE_URL`, `JUDGE_URL`, etc.), but compute nodes have no internet, so only endpoints inside the cluster network are reachable.

## Level 80: Slurm (the cluster's scheduler)

- **Login node:** has internet, so all downloads happen here. Heavy work isn't allowed (the planner build was OOM-killed at `-j192`; use `JOBS=8`).
- **Compute nodes:** have the GPUs and no internet. Jobs run offline: `HF_HUB_OFFLINE=1`, `WANDB_MODE=offline` ([slurm/common.sh](../slurm/common.sh)).
- **Accounts:** GPU jobs go to `rrg-zhu2048`. CPU jobs must use `def-zhu2048`, because `rrg` has only a GPU allocation; that's why the build job runs on a different account.
- **Rorqual GPU nodes:** 4 × H100-80GB, 64 cores, ~500GB RAM. [slurm/submit.sh](../slurm/submit.sh) requests 16 cores + 120G per GPU and one task per node.
- **The job chain** of the first run, queued up front with Slurm dependencies:

```
judge1 (running) ─┐
labeler (running) ┴─ after:  ──> build ──afterok──> judge2 ──after──┐
                                  └ stops labeler + judge1 when done        v3 (2 nodes)
                                                              afterok:build ─┘  └ stops judge2 when done
```

`after:X` means "once X has started"; `afterok:X` means "once X finished successfully". A failed build leaves v3 waiting forever instead of training on bad data. judge2 exists so v3 gets a judge with a fresh 4-day limit rather than one that started days earlier.

- **Storage:**

| Where | What | Notes |
|---|---|---|
| `/project` (1TB, shared with the group, ~87% full) | code, small data, the 8B and 4B models | |
| `/scratch/$USER/cisc451` (20TB) | venvs, uv/HF caches, judge + labeler models, `outputs/` (symlinked in) | **purged after 60 days without access**: copy keepers to `/project` or `/nearline` |
| node-local `/tmp` | Ray's temp dir (`/tmp/ray_<jobid>`) | Ray limits socket paths to ~107 characters, so this path is kept short |

### Commands

```bash
bash slurm/submit.sh smoke [alfworld|eai|both]  # 1 MIG slice, ~35 min
bash slurm/submit.sh serve [judge|both]         # 30B on 2 H100
bash slurm/submit.sh serve-labeler              # 235B FP8 on 4 H100
bash slurm/submit.sh build                      # CPU job; waits for labeler + judge
bash slurm/submit.sh when2call                  # v2 GRPO, 4 H100
NODES=2 bash slurm/submit.sh v3 KEY=VAL ...     # unified TRUST, 8 H100 over 2 nodes
bash slurm/submit.sh pipeline                   # servers -> build -> v3 in one go
DRY_RUN=1 bash slurm/submit.sh <anything>       # print the sbatch commands only
```

## Level 90: Environments and patches (why three Pythons)

| Env | Python | Why |
|---|---|---|
| `.venv-eai` | 3.8 | EAI's simulator dependency (iGibson) is pinned to 3.8 |
| `.venv-alfworld` | 3.10 | ALFWorld's PDDL games need `textworld≥1.6`, which needs 3.9+ |
| `.venv-trust` | 3.10 | torch 2.8, SGLang, verl, plus alfworld added so the smoke runner can use both |

- The smoke test uses two of them: the policy runs in `.venv-trust`, and EAI's scorer runs in `.venv-eai`.
- They're built with **uv** (no conda on this cluster).
- External repos (`TRUST`, `When2Call`, `alfworld`, `embodied-agent-interface`) are **git submodules** pinned to exact commits.
- Our changes to TRUST live in [patches/trust-env.patch](../patches/trust-env.patch), applied by `scripts/setup_trust.sh`, rather than being committed into someone else's repo. It does three things:
  1. runs the training scripts without the authors' conda install (skips conda when a venv is active);
  2. drops the hidden download of a proxy setup script from their lab's network for `https` endpoints (opt-in via `V3_PROXY_SETUP_URL`);
  3. adds the multi-node Ray support from Level 60.

## Level 100: Where this leads for the project

Once v3 finishes, there's a TRUST checkpoint. The next experiment, as I understand the proposal, is to run that checkpoint and the untrained cold-start model through the smoke harness on ALFWorld and EAI, and compare:
- whether its A/B/C/D choices are right;
- whether its uncertainty (UQ) is higher on decisions it gets wrong, the `gap` field in the smoke summary;
- whether its tasks succeed.

The missing piece is **embodied key-turn labels**. Right now every ALFWorld/EAI turn is assumed to be "B", so the smoke test's decision accuracy is meaningless. The same 235B labeler could label embodied trajectories the way it labels CM2 (proposal section 3), and the serving setup above already supports that.

### Good code to read next

- Labeler prompt: [label_cm2_trajectory_when2call.py:19](../external/TRUST/src/v3/train/labeling/label_cm2_trajectory_when2call.py#L19)
- Balancing: [build_mixed_dataset.py:125](../external/TRUST/src/v3/train/datasets/build_mixed_dataset.py#L125)
- v3 launch and all its knobs: [run_v3_cm2_aug_grpo.sh](../external/TRUST/scripts/train/run_v3_cm2_aug_grpo.sh)
- Uncertainty math: [src/uq/ppl.py](../external/TRUST/src/uq/ppl.py)
- Our Slurm layer: [slurm/](../slurm/)
