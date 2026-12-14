# Resume TRUST v3 + judge on 6–8 H100s

A trimmed version of `slurm/` that does one thing: continue the TRUST v3 GRPO run from its latest checkpoint, with the Qwen3-30B-A3B judge running in the same job.

| GPUs | Trainer | Judge |
|---|---|---|
| 8 | 4 (FSDP world size 4, rollout TP 4) | 4 (TP 4) |
| 6 | 4 | 2 (TP 2) |

The trainer stays at 4 GPUs because the batch of 128 trajectories must split evenly across FSDP ranks, so 6 ranks won't work. The judge needs TP 2 or 4, since TP has to divide the model's 4 KV heads.

## Steps

```bash
bash resume/submit.sh all                 # reshard (CPU job), then 2 chained 1-day run segments
JUDGE_GPUS=2 bash resume/submit.sh all    # 6-GPU version
DRY_RUN=1 bash resume/submit.sh all       # sbatch --test-only
```

Or run each part on its own: `bash resume/submit.sh reshard` once, then `bash resume/submit.sh run` as many times as needed. Each segment resumes from the latest checkpoint, which is saved every 25 steps.

1. **Reshard (once).** The checkpoint at step 325 was saved by 8 ranks. `reshard_fsdp.py` writes `*_world_size_4_rank_{0..3}.pt` next to it (~88 GB on scratch) without touching the 8-rank files. From then on, the 4-rank run saves 4-rank checkpoints.
2. **Run.** On Rorqual (4 GPUs per node) this is a heterogeneous job. Component 0 is the trainer node, and the batch script runs there. Component 1 is the judge node, started with `srun --het-group=1`. On a machine with 6–8 GPUs in one node, use `SINGLE_NODE=1`: GPUs 0–3 train and the rest serve the judge. Without Slurm, run `bash resume/resume.sbatch`.

The judge starts and stops with the job. If it dies, a watchdog stops training rather than letting it train on rewards from failed judge calls.

## Files

| File | Role |
|---|---|
| `submit.sh` | sbatch wrapper: `reshard`, `run`, `all`; env `JUDGE_GPUS`, `SEGMENTS`, `TIME`, `SINGLE_NODE`, `ACCOUNT` |
| `resume.sbatch` | starts the judge, waits for it, writes a per-job config, runs `external/TRUST/run_job.sh train` |
| `judge.sh` | SGLang judge on all visible GPUs; writes `outputs/endpoints/judge_<job>.env` once healthy |
| `reshard.sbatch`, `reshard_fsdp.py` | FSDP1 DTensor checkpoint resharding, N→M ranks, with a verification pass |
| `env.sh` | offline env, venv, CUDA library path |

Settings carried over from the run being resumed: `GPU_MEMORY_UTILIZATION=0.35` (0.45 ran out of memory on resume), `JUDGE_SEMAPHORE_SIZE=64`, `SAVE_FREQ=25`, async checkpoint writes, and the judge's SGLang memory and concurrency caps. To override any TRUST config key, pass `KEY=VAL` arguments to `run`.

Left out on purpose: the labeler, the build/when2call stages, the pipeline, smoke tests and evals, multi-node Ray, and the endpoint registry across separate jobs. For those, use `slurm/`.
