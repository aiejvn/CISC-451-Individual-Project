#!/bin/bash
# Branch from step 375 (before the "---" padding loops appeared at ~470) with an anti-padding reward,
# trained through step 500 to see whether the reward hacking still appears.
# Run only after the main run, the final eval and RQ2 are done (user, 2026-12-18).
#   weights: HF copy of step 375 (actor shards were deleted); optimizer: fresh Adam; ref model: step 375
#   data order: continues from global_step_375/data.pt
#   changes vs main run: TRUNC_REWARD=zero (a response cut at 2048 tokens gets reward 0), KL_LOSS_COEF 0.001 -> 0.01
set -euo pipefail
cd /root/CISC-451-Individual-Project
CK=outputs/trust/checkpoints/1gpu/v3_agent_uq/1gpu-main-local231755
# back up the repo, data, venvs and final model to /workspace first (user, 2026-12-18); no branch if it fails
bash outputs/runs/launch/backup_to_workspace.sh 2>&1 | tee -a /workspace/cisc451/backup.log
mkdir -p /dev/shm/eval_models && cp -rn outputs/trust/hf/main-step375 /dev/shm/eval_models/
PROJECT_ROOT=$PWD CISC_BRANCH_FROM=$PWD/$CK/global_step_375 TRUNC_REWARD=zero \
JUDGE_MODEL=/dev/shm/models/Qwen3-30B-A3B-Instruct-2507-FP8 POLICY_MODEL=/dev/shm/eval_models/main-step375 \
JUDGE_WAIT_MIN=40 RUN_TAG=branch375-trunc setsid nohup bash resume/train_1gpu.sbatch TOTAL_EPOCHS=1 SAVE_FREQ=25 TEST_FREQ=576 \
  ROLLOUT_N=8 MAX_RESPONSE_LENGTH=2048 ROLLOUT_MAX_NUM_SEQS=128 CHECK_MAX_TOKENS=512 \
  KL_LOSS_COEF=0.01 TOTAL_TRAINING_STEPS=500 EXPERIMENT_NAME=1gpu-branch375-trunc \
  > /workspace/cisc451/branch375_launcher.log 2>&1 < /dev/null &
echo "launched; log /workspace/cisc451/branch375_launcher.log"
