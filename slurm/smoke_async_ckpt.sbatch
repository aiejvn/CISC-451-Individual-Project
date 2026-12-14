#!/bin/bash
#SBATCH --job-name=smoke-async-ckpt
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --gpus-per-node=h100:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --output=outputs/slurm/%x-%j.out
# Small-scale checks before using them on the real run:
#   1. src/smoke_async_ckpt.py — verl's FSDPCheckpointManager with VERL_ASYNC_CKPT=1 on a tiny
#      Qwen3 model, 2 ranks (snapshot correctness, markers, reload, timeout/error paths).
#   2. Ray health-check settings from slurm/ray_cluster.sh reach the GCS (30 min tolerance).
#
#   sbatch --account=rrg-zhu2048 slurm/smoke_async_ckpt.sbatch
source "${PROJECT_ROOT:-$SLURM_SUBMIT_DIR}/slurm/common.sh"

OUT="$ROOT/outputs/smoke/async_ckpt_${SLURM_JOB_ID}"
mkdir -p "$OUT"
export PYTHONUNBUFFERED=1

echo "== 1. async checkpoint manager (2 ranks)"
torchrun --standalone --nproc_per_node=2 "$ROOT/src/smoke_async_ckpt.py" "$OUT"
echo "ckpt files:"; find "$OUT" -type f | sort | sed "s|$OUT/||"

echo "== 2. Ray health-check config"
export RAY_health_check_period_ms=10000 RAY_health_check_timeout_ms=30000 RAY_health_check_failure_threshold=180
python - <<'EOF'
import os, ray
from ray._raylet import Config
KEYS = ("health_check_period_ms", "health_check_timeout_ms", "health_check_failure_threshold")
want = {"health_check_period_ms": 10000, "health_check_timeout_ms": 30000, "health_check_failure_threshold": 180}

@ray.remote(num_cpus=1)
def worker_config():  # a process spawned by the raylet: sees the cluster's RayConfig
    from ray._raylet import Config
    return {k: getattr(Config, k)() for k in KEYS}

ray.init(num_cpus=1, num_gpus=0, include_dashboard=False, _temp_dir=os.environ["RAY_TMPDIR"])
driver = {k: getattr(Config, k)() for k in KEYS}
worker = ray.get(worker_config.remote())
ray.shutdown()
print("driver:", driver, "\nworker:", worker)
assert driver == want and worker == want, "Ray did not pick up the health-check settings"
print("ray health check: OK (tolerates", 10 * 180 // 60, "min of missed heartbeats)")
EOF
echo "SMOKE ASYNC CKPT: ALL OK"
