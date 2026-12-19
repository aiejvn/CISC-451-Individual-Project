# Launch commands for runs that feed the report (1x H200, local, no Slurm)

All from the repo root. Config per run: `outputs/runs/<job>-1gpu-<tag>/job_config.yaml` (written by the launcher
from `configs/trust/v3_train_cm2_aug_balanced_no_neg.yaml` + the KEY=VAL overrides below). TRUST/verl edits:
`patches/trust-env.patch` + `patches/trust-speed-levers.patch`. Seed: verl/TRUST defaults (data shuffle seed in
job_config.yaml); rollout sampling is not seeded per step.

## Main training run (Qwen3-4B-Instruct-2507 policy, Qwen3-30B-A3B-Instruct-2507-FP8 judge, 1 epoch = 563 steps)

Steps 1-200, job local231755, started 2026-12-17 05:11 UTC:

    JUDGE_MODEL=/dev/shm/models/Qwen3-30B-A3B-Instruct-2507-FP8 POLICY_MODEL=/dev/shm/models/Qwen3-4B-Instruct-2507 \
    JUDGE_WAIT_MIN=40 RUN_TAG=main bash resume/train_1gpu.sbatch TOTAL_EPOCHS=1 SAVE_FREQ=25 TEST_FREQ=576 \
      ROLLOUT_N=8 MAX_RESPONSE_LENGTH=2048 ROLLOUT_MAX_NUM_SEQS=128 CHECK_MAX_TOKENS=512

Paused after the step-200 checkpoint for the round-1 eval (stopped 18:23 UTC; its log also holds a partial
step 201, which was redone after the resume: drop step 201 from local231755/metrics.jsonl when merging).

Steps 201-563, job local677487, resumed 2026-12-17 ~19:00 UTC from global_step_200 (same checkpoint dir):

    echo -n 200 > outputs/trust/checkpoints/1gpu/v3_agent_uq/1gpu-main-local231755/latest_checkpointed_iteration.txt
    JUDGE_MODEL=/dev/shm/models/Qwen3-30B-A3B-Instruct-2507-FP8 POLICY_MODEL=/dev/shm/models/Qwen3-4B-Instruct-2507 \
    JUDGE_WAIT_MIN=40 RUN_TAG=main-r200b bash resume/train_1gpu.sbatch TOTAL_EPOCHS=1 SAVE_FREQ=25 TEST_FREQ=576 \
      ROLLOUT_N=8 MAX_RESPONSE_LENGTH=2048 ROLLOUT_MAX_NUM_SEQS=128 CHECK_MAX_TOKENS=512 \
      EXPERIMENT_NAME=1gpu-main-local231755

(A first resume attempt, job local660713, OOMed loading the optimizer state; fixed in fsdp_workers.load_checkpoint.)

Outputs per job: `outputs/runs/<job>-1gpu-<tag>/{metrics.jsonl,judge_calls.jsonl,gpu_mem.csv,cpu.csv,train.log,job_config.yaml}`;
rollouts (all 64 per step, with score and per-turn when2call labels):
`outputs/trust/rollout_results/v3_agent_uq/1gpu-main-local231755/train/<step>.jsonl`.

## Round-1 embodied eval (base vs step 200), 2026-12-17 18:23-18:41 UTC

Script: `outputs/eval/round1/launch/eval_round1.sh` (and `pause_at_200.sh`, which stopped training first).
Per model: ALFWorld valid_unseen, 10 episodes (seed 0), max 15 steps, --force-continue; EAI VirtualHome
action_sequencing, 50 tasks (seed 0); then eai-eval evaluate_results. Merge of step 200 to HF:

    (cd external/TRUST/third_party/verl_v0.6.1_checklist && python -m verl.model_merger merge --backend fsdp \
      --local_dir <ckpt>/global_step_200/actor --target_dir /dev/shm/eval_models/main-step200)

Round 1 predates the per-episode JSONL output (it has per-decision records without environment observations).

## Round 2: final eval + RQ2 (UQ signals), then the anti-padding branch (queued 2026-12-18 ~17:00 UTC)

    MAIN_PID=677487 setsid nohup bash outputs/eval/round2_launch.sh > /workspace/cisc451/round2_chain.log 2>&1 &

Waits for the main run to exit, merges the final checkpoint to `outputs/trust/hf/main-step<N>`, evaluates
base / step 375 / final (ALFWorld valid_unseen 60 games in 2 shards, EAI 200 tasks, seed 0, --force-continue,
--uq-samples 10, --verbalized), scores EAI, writes `outputs/eval/round2/<model>/` and `uq_separation_{action,decision}.*`,
then runs `outputs/runs/launch/branch375_trunc.sh`.

Requeued ~21:00 UTC (pid 1625197) after a fix: the chain now takes the newest checkpoint dir with
`.async_done_rank_0_of_1` instead of `latest_checkpointed_iteration.txt`, which lags one save behind.

`branch375_trunc.sh` first runs `outputs/runs/launch/backup_to_workspace.sh` (log `/workspace/cisc451/backup.log`).
It checks that the final HF model is on /workspace, then streams `repo.tar` (no venvs), `eval_runs.tar` and
`venvs.tar` to `/workspace/cisc451/backup/<stamp>/`, verified by sha256 after a read-back. If the backup fails,
the branch does not launch.

22:34 UTC: the step-563 EAI process died of CUDA OOM (9 eval processes on one GPU, about 140 GB). The chain was
replaced by `outputs/eval/round2_finish.sh`. It waits for the 8 survivors, reruns step-563 EAI from scratch once
2 survivors have exited and 30 GiB is free, then runs the same scoring, analysis, backup and branch steps. If any
eval part fails, it skips the branch.

    PIDS="<8 survivor pids>" setsid nohup bash outputs/eval/round2_finish.sh >> /workspace/cisc451/round2_chain.log 2>&1 &

23:15 UTC, at the user's request to prioritize base and step 563 over step 375: `round2_finish.sh` was replaced by
`outputs/eval/round2_prio.sh`.
- Step 375: the EAI run was killed (43 of 200 done; it is rerun from scratch later) and the 2 ALFWorld shards
  were paused with SIGSTOP.
- Step 563: EAI reran at once.
- When base and step 563 finish: they are scored and merged, and `uq_separation_*_base_vs_563` is written.
- Then: the step-375 ALFWorld shards are resumed, its EAI is rerun, and the full 3-model analysis, backup,
  export and branch run.

    BASE_PIDS="1739141 1739143 1739145" S563_PIDS="1739148 1739150" S375_ALF_PIDS="1739155 1739157" S375_EAI_PID=1739159 \
      setsid nohup bash outputs/eval/round2_prio.sh >> /workspace/cisc451/round2_chain.log 2>&1 &

01:20 UTC on 2026-12-19: the merge step in round2_launch.sh / round2_prio.sh used shutil.copy2, which fails on
geesefs (utime), so the EAI files never reached outputs/eval/round2/. base and step 563 were re-merged with
`src/merge_round2.py` and the base-vs-563 analysis was rerun. `round2_prio.sh` was replaced by:

    S375_PIDS="1739155 1739157 1770136" setsid nohup bash outputs/eval/round2_final.sh >> /workspace/cisc451/round2_chain.log 2>&1 &
