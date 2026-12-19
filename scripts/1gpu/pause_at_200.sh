#!/bin/bash
# Wait for the step-200 async checkpoint to be fully on disk, then stop the main run (launcher 231755).
CK=/root/CISC-451-Individual-Project/outputs/trust/checkpoints/1gpu/v3_agent_uq/1gpu-main-local231755/global_step_200/actor
while [ ! -f "$CK/.async_done_rank_0_of_1" ]; do
  kill -0 231755 2>/dev/null || { echo "launcher gone before step 200 checkpoint finished"; exit 1; }
  sleep 30
done
echo "[$(date '+%T')] step 200 checkpoint complete:"; ls -la "$CK"
kill -TERM 231755
for i in $(seq 1 60); do kill -0 231755 2>/dev/null || break; sleep 5; done
sleep 10
echo "[$(date '+%T')] launcher alive? $(kill -0 231755 2>/dev/null && echo yes || echo no)"
ps -eo pid,args | grep -E "main_ppo|sglang|judge.sh|ray::" | grep -v grep | head
nvidia-smi --query-gpu=memory.used --format=csv
