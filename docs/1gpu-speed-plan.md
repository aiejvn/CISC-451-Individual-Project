# 1-GPU TRUST v3: rollout speed levers (working plan)

Updated 2026-12-16. Companion to the handoff "faster rollouts for TRUST v3 on one GPU (levers 1–4)".
Nothing is committed; all changes are in the working tree.

## Decisions so far

| Topic | Decision |
|---|---|
| Goal | Actually **run** the scaled-down version here (one H200), not just write code |
| Machine | Container with 1× H200 (140 GiB usable), 96 CPUs, 2 TB RAM. No Slurm: the launcher runs as `bash` |
| GPU memory | Use the full H200 (no 80 GB emulation) |
| Policy | `models/Qwen3-4B-Instruct-2507` (TRUST runs without thinking, so the instruct model stands in for the cold-start SFT; override with `POLICY_MODEL=`) |
| Judge | **One** judge: `Qwen3-30B-A3B-Instruct-2507-FP8` on the same GPU, served as `Qwen/Qwen3-30B-A3B-Instruct-2507` (same name and model family as the 8B runs, so the UQ strict-PPL reference model is unchanged) |
| Lever 4a (judge FP8 KV) | **Skipped**. Judge KV stays bf16. No two-judge replay |
| Checkpoints | Async writer (`VERL_ASYNC_CKPT=1`) + `MAX_CKPT_TO_KEEP=1`. verl deletes the previous checkpoint *before* writing the next, so at most one is on disk (a crash mid-save leaves none) |
| Storage | Venv and uv/pip caches on local disk. Models, data and `outputs/` on `/workspace/cisc451/` (symlinked into the repo). `/workspace` is geesefs: no `chmod`, and appends from several processes are unsafe there, so judge-call logs go to local `/tmp` and are copied at job end |

## Memory plan (estimates, to be checked against the engines' startup logs)

KV per token: Qwen3-4B policy 144 KiB (bf16); Qwen3-30B-A3B judge 96 KiB (bf16).

| Phase | Item | GiB |
|---|---|---|
| Rollout | Judge static pool (`--mem-fraction-static 0.40`): ~31 weights + ~24 KV (~260k tokens) | ~56 |
| | Judge non-static (CUDA graphs, activations) | ~3 |
| | Actor and ref (FSDP2 `offload_policy`, ref offloaded) | ~1 |
| | Policy SGLang static pool (cumulative 0.85): ~8 weights + ~50 KV (~360k tokens) | ~60 |
| | Headroom (1 − 0.85) | ~21 |
| Training | Judge stays resident; policy engine freed (`FREE_CACHE_ENGINE=True`) | ~59 |
| | Logits at `ppo_max_token_len_per_gpu=16384` (~10 fp32 plus bf16 copies) | ~10–15 |
| Host RAM | fp32 params, grads, Adam (~64 GB) + ref (~8 GB) + Ray object store (16 GB) | ~100 GB of 2 TB |

Lever 2 needs 128 concurrent sequences: ~2k live tokens each is ~260k, which fits. The worst case
(128 × 5120) does not; watch for "retract" messages.

## Findings from reading the code (differences from the handoff)

1. **There is no simulated user turn.** The 6000-token call in `checklist_interaction.py` is a per-turn
   **checklist verdict** (strict JSON: four analysis strings, then `answer`). The next user message comes
   from the dataset. If the verdict is cut off, parsing fails, the call returns `(False, False)`, and the
   interaction **ends the trajectory**. Its cap is now `CHECK_MAX_TOKENS` (the handoff called it
   `USER_SIM_MAX_TOKENS`). It is logged as `kind: "check"`.
2. **In the CM2-aug config, the UQ reward probably never reads rollout log-probs.** Rollout log-probs
   are in every batch (`calculate_log_probs=True`). But CM2-like samples are scored by
   `compute_trajectory_when2call_reward`, which is not given log-probs, so `seq_ppl=None`, and
   `ppl_gt`/`ppl_neg` come from the **judge's** strict perplexity (`_strict_action_ppl`). Only
   non-CM2 sources (When2Call, `cm2_turn_action`) use `rollout_log_probs`.
   **Confirmed 2026-12-16:** the transferred `cm2_aug_only_balanced_{train,train_split_val,val}` parquets
   are 100% `nvidia_nemotron_checklist` (4611 / 64 / 310 rows), all CM2-like. So lever 4c
   (`UQ_LOGPROB_SOURCE=actor`) does nothing in this run, and lever 4b (policy FP8 KV) only affects
   importance-sampling and veto statistics, not the reward.
3. **Bypass mode is off**, so `old_log_probs` really is recomputed by the actor (4c is meaningful where
   it applies).
4. **The checklist reward judge cap is 512 tokens** (`JUDGE_MAX_NEW_TOKENS`, reward manager). The
   verdict JSON has four free-text fields, so it may already be truncating. Phase 0 logs it as
   `kind: "reward"`; check its `finish_reason == "length"` and parse-fail rates.
5. **Handoff flags, unchanged:** the policy sees only 256 characters of each tool result
   (`max_tool_response_length`); the judge's `analysis` field is thrown away; exact-match tool calls
   skip the judge.

## What is implemented

| Piece | Where |
|---|---|
| Task 0a: `V3_EXTRA_HYDRA_ARGS` appended to the Hydra args | `external/TRUST/scripts/train/run_v3_cm2_aug_grpo.sh` |
| Task 0b: 1-GPU launcher (judge first; per-job YAML with the base values; watchdog; per-run folder with train log, judge log, judge-call logs, `nvidia-smi` memory trace) | `resume/train_1gpu.sbatch` |
| Judge served name is configurable (`JUDGE_SERVED_NAME`; default unchanged for the 8-GPU job) | `resume/judge.sh` |
| Phase 0.1: `JUDGE_CALL_LOG` (one line per call: kind, tool, completion tokens, finish reason, parse OK) and `JUDGE_PAYLOAD_EVERY` sampling. Kinds: `tool`, `check`, `reward` | `verl/utils/judge_call_log.py` + tool, verdict and reward call sites |
| Rollout dumps add exact `response_len`, `response_cap`, GRPO `uid`, `num_turns` | `verl/trainer/ppo/ray_trainer.py` |
| Phase 0.2 stats (response tokens and share at cap, tool calls, turns, think tokens, identical-reward groups; judge tokens, length and parse-fail rates per kind, suggested caps) | `src/rollout_stats.py` |
| Lever 3: `TOOL_SIM_MAX_TOKENS`, `CHECK_MAX_TOKENS` (defaults 8000/6000) | tool and interaction YAMLs |
| Lever 4c: `UQ_LOGPROB_SOURCE=rollout\|actor` (default `rollout`). In `actor` mode the reward runs after old log-probs; startup error with async reward or bypass mode; validation keeps the rollout source (it has no old log-probs) | `ray_trainer.py`, `src/v3/train/rewards/mixed_reward_manager.py` |
| New env vars added to the Ray passthrough list | `verl/trainer/constants_ppo.py` |

All TRUST edits are also saved as `patches/trust-speed-levers.patch`, on top of `trust-env.patch`, so
they can be re-applied to the modified TRUST tree arriving in `rorqual-migration/external_trust_code/`.
They will be folded into `trust-env.patch` once the final tree is settled.

**Tested so far:** the logging helper (8 processes, 1,600 calls, no torn lines) and the judge half of
`rollout_stats.py`. Everything else compiles but has not run yet.

## Setup status

- [x] TRUST submodule checked out; `trust-env.patch` applied
- [x] Models: Qwen3-4B-Instruct-2507 (policy), Qwen3-30B-A3B-Instruct-2507-FP8 (judge); base Qwen3-4B and Qwen3-4B-Instruct-2507-FP8 also downloaded, unused
- [x] Venv (`.venv-trust`): torch 2.8+cu128, sglang 0.5.5, ray 2.54, transformers 4.57.1, hub 0.36.2. Two setup-script fixes: pin `huggingface_hub<1.0` (`-U` had pulled 2.7, which breaks transformers); skip ALFWorld when its submodule is not checked out
- [ ] `setup_trust.sh data` (CM2 RL data from HF): not run; may not be needed now that the transferred parquets are here
- [ ] Transfer from Rorqual (`rorqual-migration/`): in progress. Training parquets and `v3_29278996.yaml` have arrived
- [x] Modified TRUST code (`rorqual-migration/external_trust_code`): identical to pinned commit + `trust-env.patch` (code, scripts, configs; data/outputs/logs excluded), so the local tree needs no merge
- [ ] `setup_trust.sh configs`, then point the config at the transferred parquets
- [x] Check `oc.decode` gives ints in the tool and interaction configs (defaults 8000/6000; env overrides resolve as int)

## Run plan (revised 2026-12-16: no per-lever ablations)

One smoke run with the levers on, then the main run straight away, then the embodied evaluation. Without
a baseline run there are no per-lever speed numbers. The checks below stand in for A/B comparisons: a lever
is turned off only if its check fails.

Common launch (models staged on the RAM disk; the copies on `/workspace` load more than 20× slower):

```bash
export JUDGE_MODEL=/dev/shm/models/Qwen3-30B-A3B-Instruct-2507-FP8 POLICY_MODEL=/dev/shm/models/Qwen3-4B-Instruct-2507
RUN_TAG=<tag> bash resume/train_1gpu.sbatch ROLLOUT_N=8 MAX_RESPONSE_LENGTH=2048 ROLLOUT_MAX_NUM_SEQS=128 \
  CHECK_MAX_TOKENS=512 [TOTAL_TRAINING_STEPS=..] [SAVE_FREQ=..] [TEST_FREQ=..]
python src/train_progress.py outputs/runs/<job>-1gpu-<tag>        # every 10 steps in the main run
```

Launcher defaults set by the smoke runs: policy engine resident (`FREE_CACHE_ENGINE=False`, as on Rorqual);
cumulative engine memory fraction 0.55 (`POLICY_MEM_FRACTION`); micro-batch token budget = prompt + response
(`PPO_MAX_TOKEN_LEN`); thread pools capped at 8 (container pids limit 6656); `TRAIN_ON_GPU=1` (engine frees memory
during training, actor trains on the GPU; `0` = engine resident + FSDP2 CPU offload); Ray CPUs 32 (`RAY_CPUS`); HF caches on local disk.

| Stage | Settings | Status |
|---|---|---|
| Smoke | 3 steps, `SAVE_FREQ=2`, FP8 KV, 8 actor threads | **passed** (results below) |
| T2 | 2 steps, no save or validation, bf16 KV, 64 actor threads, `CHECK_MAX_TOKENS=512` | done: more threads made the update slower; bf16 KV gives Pearson 0.997 |
| T3 | `TRAIN_ON_GPU=1`: engine frees memory during training, actor trains fully on the GPU | **passed**: update 63–69 s, step ~3 min |
| Main | 1 epoch = 576 steps, `SAVE_FREQ=25`, `TEST_FREQ=576`, GPU mode, bf16 KV, `CHECK_MAX_TOKENS=512` | **started 2026-12-17 ~03:20**, ~29 h estimated |
| Embodied eval | trained checkpoint on ALFWorld (`.venv-alfworld`) and EAI VirtualHome (`.venv-eai`) | environments built |
| UQ-signal comparison | Which uncertainty signal best separates correct from incorrect embodied decisions, per unit of compute; run on the GPU once training ends, in the same pass as the final eval; see "UQ-signal comparison" below | **added 2026-12-18**, after training |
| Anti-padding branch from step 375 | Re-train steps 376-500 from the step-375 weights with `TRUNC_REWARD=zero` + `KL_LOSS_COEF=0.01` to test whether the "---" padding hack (steps ~470+) still appears; see "Reward hacking in the main run" below | **added 2026-12-18**; only after the eval, RQ2 and the rest of the checklist (user) |
| Replication package (Tier 0) | CPU-only `python reproduce.py` that rebuilds every reported number from shipped artifacts; see "Replication package (Tier 0)" below | **added 2026-12-18**, after eval |

Lever decisions from the smoke run:

| Lever | Check | Result | Decision |
|---|---|---|---|
| 1 (N=8) | identical-reward groups < ~50% | 37.5% | keep |
| 1b (length) | clip < 2% and p95 ≤ 1536 | clip 0%, p95 1202, max 1478 | keep 2048 (rollout is not the bottleneck; max is close to 1536) |
| 2 (128 seqs) | no KV retraction | none; only 64 sequences per step | keep (harmless) |
| 3 (judge caps) | p99 rounded up to 128 | checklist verdict p99 402 → 512; tool simulator never called | `CHECK_MAX_TOKENS=512`; tool cap stays at its default |
| 4b (policy FP8 KV) | veto < 1%, Pearson ≥ 0.98 | FP8: veto 0.5%, Pearson 0.974; bf16 on the same prompts: Pearson 0.997 | **rejected**: KV memory is not a constraint |
| 4c | n/a | data is 100% CM2-like | skipped |

## Results

| Run | step s | gen s | update s | resp mean | clip % | turns | check p99 | veto % | Pearson | GPU util % | notes |
|---|---|---|---|---|---|---|---|---|---|---|---|
| smoke | 343 | 75 | 229 | 433 | 0 | 6.1 | 402 | 0.5 | 0.974 | 58 | update CPU-bound (GPU ~5% busy); ckpt 51–56 s, one on disk; validation 22 min |
| T2 (bf16 KV, CPU offload, 64 threads) | 384–679 | 64–115 | 282–520 | | 0 | | 417 | 0–1.6 | 0.997 | 27 | threads not the bottleneck |
| T3 (bf16 KV, GPU training) | 179–234 | 73–119 | 63–69 | | 0 | | 437 | 0 | 0.997 | 60 | actor peak 75.5 GiB alloc; GPU memory 139.8 GiB max (full) |
| main (final 10) | | | | | | | | | | | |

Reward-judge cap test (2026-12-17, same prompts for steps 1–10; user rule: keep 768 only if it makes a difference):
at 512, 1 of 84 verdicts was capped (and failed JSON); at 768, 0 of 74, with a max of 385 tokens, so no verdict
needed more than 512. Mean score 0.579 at 512 vs 0.572 at 768 (step sd ~0.13). **No difference, so the cap
returns to 512** (`JUDGE_MAX_NEW_TOKENS` default, as on Rorqual). The main run restarted from step 0 at 05:11.

Smoke failures, each fixed in the launcher before the next try:
1. The judge took more than 20 min to load from `/workspace`, so both models are now staged on `/dev/shm`.
2. The HF datasets cache called chmod on geesefs, so HF_HOME is now on local disk.
3. The run hit the pids limit (6656), so thread pools are capped at 8.
4. `free_cache_engine=True` crashed SGLang on the first wake_up, because the weights were never released.
5. The GPU ran out of memory at a 0.70 and a 0.62 memory fraction, and at 16k and 8k micro-batch token
   budgets.
6. A 4k budget is smaller than one padded sequence.

## Open questions

- ~~Does the training parquet contain only CM2-like sources?~~ Yes (100% `nvidia_nemotron_checklist`), so R5 is skipped.
- ~~How does the modified TRUST tree differ from the pinned commit?~~ It doesn't: pinned + `trust-env.patch`.
- Base Qwen3-4B response lengths and formats are not representative. Redo the Phase 0 lengths and
  lever 1b once the 4B cold start exists.

## Replication package (Tier 0) — added 2026-12-18, final stage after the embodied eval

The course requires a replication package that lets the TA reproduce every result in the report. The TA
cannot get a B300, and grades about 30 projects, so the package targets **Tier 0 only**: one CPU-only command,
under 5 minutes, that recomputes every table and figure in the report from artifacts we ship. Retraining and
re-running the eval are documented, not expected.

**Key rule: Tier 0 starts from the rawest outputs we can share, not from final numbers.** The script
recomputes metrics from per-episode and per-rollout records, so the TA checks real analysis code, not a
reprinted CSV.

What this asks of the training and eval stages (they must save these, in a stable format, as they run):

- [x] Training: per-step metrics (reward, judge score, veto, lengths, timing) exported to CSV/JSONL from the run logs.
      Saved: verl file logger, `outputs/runs/<job>-1gpu-<tag>/metrics.jsonl` (125 keys per step), two files for the main
      run (local231755 steps 1-200, local677487 steps 201+; drop the partial step 201 from the first).
- [ ] Training: rollouts with judge verdicts, at least a sample per step, enough to recompute the reward stats in the report.
      Partial: all 64 rollouts per step are saved (`rollout_results/.../train/<step>.jsonl`: prompt, transcript, score,
      per-turn when2call labels, length, cap) plus per-call judge stats (`judge_calls.jsonl`). Judge verdict text per
      checklist item is not saved (JUDGE_PAYLOAD_EVERY=0) and can't be recovered without re-judging; user to decide.
- [ ] Eval (ALFWorld and EAI VirtualHome, base and trained): one JSONL record per episode with task id, split,
      model, full transcript (actions and environment feedback), success flag, tool-call decisions, and any
      uncertainty or confidence values used in the analysis.
      Built into `src/smoke_trust_embodied.py` (2026-12-18): `<bench>_<model>_episodes.jsonl`, with ALFWorld game id and
      per-step observations; `src/join_eai_success.py` adds per-task EAI success from eai-eval. Ticks when the final eval runs.
      Round 1 (step 200) predates this: per-decision records, no observations (recoverable by replaying commands).
- [x] UQ-separation analysis (`src/analyze_uq_separation.py`): its inputs saved as files, not recomputed from the GPU.
      It reads `*_decisions.jsonl` and `eai_eval/**/error_info.json` from each eval dir; both are saved.
- [x] Seeds, configs and exact launch commands for every run that feeds the report.
      `outputs/runs/LAUNCH_COMMANDS.md` (main run, resume, round-1 eval), `job_config.yaml` per run, eval scripts in
      `outputs/eval/round1/launch/`. Keep it updated for later runs.

Package contents (built after the eval):

- [ ] `artifacts/`: the files above, compressed (GitHub release, or Zenodo if too large for the repo).
- [ ] `reproduce.py` (run as `python reproduce.py`, or `uv run reproduce.py` with deps declared inline, PEP 723): pinned deps, no GPU, no network beyond fetching `artifacts/`;
      prints each table and figure with its report label and fails loudly on any mismatch.
- [ ] `REPLICATION.md`: what to run, expected runtime and output, and a map from each report result to the file
      that produces it.
- [ ] Documented, not run: checkpoint link (HF Hub) and eval command; full training command, configs, seeds,
      hardware, wall-clock time; data-license statement for each benchmark (what we redistribute, what we only
      give a download script and checksums for).
- [ ] Final check: run `python reproduce.py` from a fresh clone on a CPU-only machine.

Not doing: a GPU eval tier for the TA, or a small-model training smoke tier (too costly for us; the TA won't run them).

## UQ-signal comparison — added 2026-12-18, runs once training frees the GPU

Question: which uncertainty signal (perplexity as in TRUST, semantic uncertainty, sampling-based, verbalized,
token-level) best separates correct from incorrect embodied decisions, and at what compute cost?

Setup (same harness as the eval, `src/smoke_trust_embodied.py --uq-samples 10 --verbalized`):
- Decision states: those visited by the greedy run (ALFWorld valid_unseen with --force-continue, a decision at
  every step; EAI VirtualHome action sequencing, one decision per task). Sampled continuations score the state
  but don't advance the environment.
- Correct label: the action is valid (admissible ALFWorld command; EAI plan executes per eai-eval), as in
  `src/analyze_uq_separation.py`; `--label decision` uses decision == gold (B) instead.
- Signals per decision (higher = less confident):
  - `uq_option`, `uq_chosen`: TRUST's 4-option and chosen-option PPL at the decision point (4 teacher-forced passes).
  - `ans_nll_mean`, `ans_ent_mean`, `ans_ent_max`: token NLL / entropy of the greedy answer (free, from its logits).
  - `se_entropy`: discrete semantic entropy over K=10 samples at T=1 (top-p 1, top-k off), each sample a full
    two-stage decode; semantic class = the action it would execute (normalized ALFWorld command; EAI plan with
    step order kept), else its non-tool decision letter.
  - `sample_disagree`: share of the K samples whose class differs from the greedy action.
  - `letter_entropy`: entropy of the sampled A/B/C/D decisions.
  - `uq_verbal`: 1 - verbalized confidence (0-100), one extra short turn.
- Cost per signal: extra seconds and generated tokens per decision (`cost` field per record).
- Metric: AUROC of each signal as a detector of incorrect actions, bootstrap 95% CI, against extra seconds per decision.
- Models: base Qwen3-4B-Instruct-2507 and the final checkpoint (step 563); step 200 optional (merged copy in /dev/shm).
- Size, for usable CIs (round 1 had 18-35 invalid actions per cell, CI width about 0.3): ALFWorld 60 of the 134
  unseen games, EAI 200 of the 342 tasks, seed 0. Estimate about 2-3 GPU-hours per model, run as parallel
  processes on the free GPU.

- [x] Harness: signals, cost accounting and per-episode JSONL (CPU smoke-tested on ALFWorld and EAI, 2026-12-18)
- [x] `src/analyze_uq_separation.py`: all signals, cost column, `--label action|decision`
- [ ] Run on the GPU after training (with the final eval)
- [ ] Results table and cost-vs-AUROC figure

## Reward hacking in the main run — added 2026-12-18

From about step 470 the policy pads responses with a repeated short unit (mostly "---", some repeated error tool
calls) until the 2048-token cap. Share of outputs ending in such a loop (`loop_check`: last 600 chars are one
unit repeated): 0% at steps 371-400, 0.2-1.1% at 441-470, 5.6% at 471-480, 15.2% at 481-490, 26.4% at 491-500.
The reward pays for it: at steps 491-500 capped responses scored 0.708 vs 0.547 uncapped (checklist items done
before the padding still count, and being cut at the cap costs nothing). The user chose to finish the epoch
unchanged (2026-12-18). HF copies kept for the eval: `outputs/trust/hf/main-step{200,375,500}`; step 375 is the
last checkpoint before the loops.

Branch experiment (prepared, not run): `outputs/runs/launch/branch375_trunc.sh`. Weights from the step-375 HF
copy (its actor shards were deleted, so Adam restarts and the reference model is step 375), data order from
`global_step_375/data.pt` (env `CISC_BRANCH_FROM`, patched `_load_checkpoint`), `TRUNC_REWARD=zero` (patched
`mixed_reward_manager`: a response cut at the cap gets reward 0), `KL_LOSS_COEF=0.01`, stop at step 500.
About 125 steps, about 9 h. Run only after the eval, RQ2 and the rest of the checklist.

- [x] Patches (env-gated, off by default) and launcher
- [ ] Run after the checklist; compare loop share and reward with the main run at matched steps (471-500)
