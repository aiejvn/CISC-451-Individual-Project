# Job handoff — 2026-11-23

## Cluster state: everything is blocked until about Nov 30

- Rorqual's `/scratch` is down for scheduled maintenance. Reservation `SCRATCH202611` covers all nodes from **2026-11-23 11:36 to 2026-11-30 11:36**.
- `/scratch/kwang103` is unmounted, so these all point to `/scratch/kwang103/cisc451/...` and can't be reached:
  - `outputs/` (checkpoints, eval results, endpoint files, slurm `.out` files)
  - all three venvs (`.venv-trust`, `.venv-eai`, `.venv-alfworld`)
- Nothing can run until the window ends: pending jobs show `ReqNodeNotAvail, Reserved_for_maintenance`.
- **Still readable on `/project`:**
  - archived logs in `logs/runs/<jobid>-<name>/`
  - the ledger, `logs/runs/ledger.tsv`
  - code
  - the report

**Purge risk:** `/scratch` is purged after 60 days without access. The checkpoints were last touched on Nov 23, so they're safe until about late January. Copy anything you need to keep to `/project`, which is 87% full, so copy selectively.

## Finished runs

| Run | Job | Result |
|---|---|---|
| Outcome-only GRPO baseline | 27325067 (resumed from step 50) | **Finished all 563/563 steps** (Nov 23 01:52, exit 0). Final checkpoint: `outputs/trust/checkpoints/outcome_only/v3_agent_uq/outcome-only-baseline/global_step_563`. Final CM2 validation reward: mean@4 0.409, best@4 0.539. A DataLoader worker was killed *after* the final save and validation; this doesn't matter. |
| TRUST, first attempt | 27286611 | Reached step 100, then was cancelled on purpose so it could restart with the faster reward code. Checkpoints were saved at steps 50 and 100. |
| Embodied evals | 27298619, 27299581, 27300939, 27300940, 27320511, 27326444 | Cold-start, outcome-only@50, TRUST@50, TRUST@100. These results are in `report/experiment.tex` Table `tab:results`. |
| Judge servers | 27286497 (TRUST), 27307683 (baseline) | **Cancelled by the admins for the maintenance** (Nov 23 12:06), so no judge is running now. |

## Current plan (2026-12-13)

- **Why the Nov 30 plan failed:** segments 28114666 and 28114668 both died after 1 second with exit 2. The judge-wait loop in `slurm/train_trust.sbatch` ran under `set -e` and exited when the brand-new endpoint folder didn't have its `judge.env` yet. It's fixed with `|| true`. Judges 28114662 and 28114667 then sat idle until they hit their time limits.
- **Resubmitted on `rrg-zhu2048`, 3 nodes total:**
  - Judge 29278995: 4 GPUs, 48-hour limit, endpoint file in `outputs/endpoints/final`.
  - Training 29278996: 2 nodes, 36-hour limit, starts once the judge starts.
- **Training settings:** resumes from step 225 and runs to 563 (about 30 h), with `STOP_SERVERS=judge STOP_SERVERS_ON_FAIL=1`, so the judge stops whether training succeeds or fails.

## Plan of 2026-11-30 (superseded)

- **What failed:** segment 27951523 trained from step 100 to step 249 (about 5.3 minutes per step). It died at 17:52 on Nov 28 when its head node rg21707 crashed during the step-250 checkpoint; Ray marked the node dead.
- **Checkpoint state:** `global_step_250` is incomplete because it has no `data.pt`, so training resumes from **step 225**.
- **Queue:** the old follow-on segments were estimated to start on Dec 2, after the old judge expired. I cancelled them and judge 27942668, and resubmitted on `rrg-zhu2048`.
- **Segment A:**
  - Judge JA 28114662 (1 day), endpoint file in `outputs/endpoints/segA`.
  - Training SA 28114666 (2 nodes, 23.5 h) starts when JA starts.
  - Expected progress: about step 225 → 490.
- **Segment B:**
  - Judge JB 28114667 (12 h), endpoint file in `outputs/endpoints/segB`. It becomes eligible 23 h after JA starts.
  - Training SB 28114668 (11.5 h) waits for JB to start and for SA to end.
  - It finishes the remaining steps to 563, then stops JB.
- **Why the endpoint folders are separate:** each training segment reads its own judge's endpoint file, so it can't latch onto a judge that is about to expire.

## Resubmitted again 2026-11-28 on `def-zhu2048` (superseded)

The judge estimate on rrg had slipped to Nov 29. The `def-zhu2048` account starts about 40 hours earlier. These jobs replace the 2026-11-27 ones, which are cancelled.

- **Judge:** 27942668.
- **TRUST segments:** 27942669 → 27942670 → 27942671, with the same settings as before.
- **Outcome-only evals:** step 100 is 27942713 and step 563 is 27942714. Both are done; results are in `tab:results` and `outputs/eval/uq_separation_step100_563.json`.
- **Segment 27942669 ran out of GPU memory** in its first weight update after resume, at `GPU_MEMORY_UTILIZATION=0.45`. I cancelled its two follow-on segments.
- **Current chain:** 27951523 → 27951524 → 27951525, with `GPU_MEMORY_UTILIZATION=0.35`.

## Resubmitted 2026-11-27 (superseded)

- **Judge 27894313:** 3-day walltime.
- **TRUST segments:** 27894315 → 27894316 → 27894317. Each is 2 nodes, 1 day, and resumes from step 100.
  - Segment 1 waits for the judge to start (`after:`).
  - The others chain with `afterany`.
  - Settings: `GPU_MEMORY_UTILIZATION=0.45 JUDGE_SEMAPHORE_SIZE=64 SAVE_FREQ=25 STOP_SERVERS=judge`.
- The outcome-only@100 eval has not been resubmitted.

## Pending jobs — CANCELLED 2026-11-26 (all four below; resubmit when resuming)

To resume TRUST, run `NODES=2 GPU_MEMORY_UTILIZATION=0.45 JUDGE_SEMAPHORE_SIZE=64 SAVE_FREQ=25 bash slurm/submit.sh v3`. Start a judge first. It resumes from the latest TRUST checkpoint (step 100).

| Job | What | Notes |
|---|---|---|
| 27330247 → 27330248 → 27330249 | TRUST GRPO, three chained 1-day segments (`afterany`), 2 nodes × 4 H100 | These resume from TRUST `global_step_100`, which leaves 463 steps. Settings: `GPU_MEMORY_UTILIZATION=0.45`, `JUDGE_SEMAPHORE_SIZE=64`, `SAVE_FREQ=25`, `STOP_SERVERS=judge`. **They need a live judge (see below).** |
| 27341440 | Embodied eval of **outcome-only@100** (submitted by the watcher Nov 21) | The watcher process that was supposed to run the analysis afterwards has died, so run the analysis by hand (below). |

## What to do when `/scratch` is back

1. **Check the mount:** `ls /scratch/kwang103/cisc451/outputs/trust/checkpoints/`.
2. **Start a judge for TRUST before its segments start:** `bash slurm/submit.sh serve judge`.
   - **Why:** `outputs/endpoints/judge.env` still points to the dead job 27286497. The training script waits up to 180 minutes (`ENDPOINT_WAIT_MIN`) for a live judge and then fails. Because the segments are chained with `afterany`, each failed segment would release the next, and all three would be wasted.
   - **Safer option:** run `scontrol hold 27330247` now, then `scontrol release 27330247` once the judge job is `RUNNING`.
   - **How the endpoint gets updated:** the new judge writes a fresh `judge.env`, and TRUST picks it up automatically.
   - **Baseline judge:** the baseline's separate judge (`ENDPOINT_DIR=outputs/endpoints/baseline`) is no longer needed.
3. **Once eval 27341440 finishes, run the analysis:**
   ```bash
   .venv-trust/bin/python src/analyze_uq_separation.py \
     outputs/eval/cold-start outputs/eval/outcome-only-step50 outputs/eval/trust-step50 \
     outputs/eval/trust-step100 outputs/eval/outcome-only-step100 \
     --json outputs/eval/uq_separation_step100_4way.json
   ```
   Then add an `Outcome-only@100` row to `tab:results` and delete "(outcome-only has not yet reached step 100)" from its caption. The Results text can then make a matched comparison at step 100.
4. **Evaluate the final baseline** (optional, but needed for the end-of-training comparison):
   ```bash
   MODEL=outputs/trust/checkpoints/outcome_only/v3_agent_uq/outcome-only-baseline/global_step_563 \
   NAME=outcome-only-step563 sbatch --account=rrg-zhu2048 slurm/eval_embodied.sbatch both
   ```
5. **When TRUST reaches 563**, run the same command for TRUST's final checkpoint (`outputs/trust/checkpoints/.../global_step_563`, NAME=`trust-step563`), then analyze all final models together.

## Time estimates

- TRUST with the faster reward code takes about 4–6 minutes per step, so the remaining 463 steps need about 1.5–2 days of 8-GPU time. The three 1-day segments cover this with margin.
- If maintenance ends on schedule and the queue is normal, TRUST should finish around **Dec 2–3**.
- Moving the segments to `def-zhu2048` might start them sooner, but that hasn't been decided.

## Where things live

- **Submit jobs:** `slurm/submit.sh`; `DRY_RUN=1` prints the sbatch commands without submitting.
- **Logs:** every job archives its logs to `logs/runs/<jobid>-<name>/` when it exits (`slurm/archive_logs.sh`). The archive holds the slurm output, Ray logs, job config and MCP log, with keys redacted.
- **Live job output (on scratch):** `outputs/slurm/<name>-<jobid>.out`.
- **Changes to TRUST:** all of them are in `patches/trust-env.patch`.
- **How the setup works:** `docs/how-it-works.md`.

## Known issues and settings

- **Out of memory on resume, in `clip_grad_norm_`:** set `GPU_MEMORY_UTILIZATION=0.45`; the current segments already use it.
- **Judge out of memory:** use 4 GPUs with `--mem-fraction-static 0.65`. Don't set `expandable_segments`, because it breaks CUDA graph capture.
- **Slow reward phase:** fixed by running the checklist judge calls concurrently (in `patches/trust-env.patch`) and by `JUDGE_SEMAPHORE_SIZE=64`.
- **Judge output that isn't valid JSON:** the training log warns `reward response is not a JSON object` now and then. These are isolated; the call passes and training continues.

## Not done yet

- **Nothing is committed.** `slurm/`, `patches/`, `docs/`, `src/analyze_uq_separation.py` and `src/data_stats.py` are untracked, and the report and setup scripts have uncommitted changes.
- **The report still uses decision letters (A/B/C/D) in places.** These are in `experiment.tex` (lines 13, 38, 51, 62) and in `data.tex` (CM2 label counts, the quality paragraph, and the Table 1 caption). They should become *direct answer / tool call / ask / decline*.
