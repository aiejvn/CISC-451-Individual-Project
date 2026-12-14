# Sourced by slurm/train_trust.sbatch: start a Ray cluster over this Slurm allocation
# (one `ray start` per node via srun) and export RAY_ADDRESS / RAY_HEAD.
#   start_ray_cluster [object_store_bytes]
start_ray_cluster() {
  local osm="${1:-4294967296}" nodes head port cpn i n=0 role
  mapfile -t nodes < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
  head="${nodes[0]}"
  port="$(python -c 'import socket; s=socket.socket(); s.bind(("", 0)); print(s.getsockname()[1])')"
  cpn="${SLURM_CPUS_PER_TASK:-$(nproc)}"
  echo "starting Ray: head=$head:$port nodes=${nodes[*]} gpus/node=$NGPU cpus/node=$cpn"
  # Slurm also sets ROCR_VISIBLE_DEVICES on GPU steps; verl's workers refuse to start when it
  # is set alongside the CUDA_VISIBLE_DEVICES that Ray assigns, so ray start runs without it.
  # Ray's GCS marks a node dead after ~15 s without a heartbeat (default 3 s x 5). Twice a worker
  # node was declared dead while writing an 88 GB checkpoint to Lustre (steps 250 and 350), which
  # killed the run; tolerate up to 30 min of missed heartbeats instead (10 s period x 180 failures).
  # A genuinely dead node is then detected late, but the run is lost either way.
  export RAY_health_check_period_ms="${RAY_health_check_period_ms:-10000}"
  export RAY_health_check_timeout_ms="${RAY_health_check_timeout_ms:-30000}"
  export RAY_health_check_failure_threshold="${RAY_health_check_failure_threshold:-180}"
  for i in "${!nodes[@]}"; do
    if [ "$i" = 0 ]; then role=(--head --port="$port"); else role=(--address="$head:$port"); fi
    srun --overlap --nodes=1 --ntasks=1 -w "${nodes[$i]}" \
      env -u ROCR_VISIBLE_DEVICES -u HIP_VISIBLE_DEVICES ray start "${role[@]}" --node-ip-address="${nodes[$i]}" --num-cpus="$cpn" --num-gpus="$NGPU" \
        --object-store-memory="$osm" --temp-dir="$RAY_TMPDIR" --disable-usage-stats --block \
      > "$ROOT/outputs/slurm/ray-${SLURM_JOB_ID}-${nodes[$i]}.log" 2>&1 &
    [ "$i" = 0 ] && sleep 30
  done
  export RAY_ADDRESS="$head:$port" RAY_HEAD="$head"
  for _ in $(seq 60); do
    n=$(python -c "import ray; ray.init(address='$RAY_ADDRESS', logging_level='ERROR'); print(sum(x['Alive'] for x in ray.nodes()))" 2>/dev/null || echo 0)
    [ "$n" -ge "${#nodes[@]}" ] && break
    sleep 10
  done
  if [ "$n" -lt "${#nodes[@]}" ]; then
    echo "error: Ray cluster has $n/${#nodes[@]} nodes; see outputs/slurm/ray-${SLURM_JOB_ID}-*.log" >&2
    return 1
  fi
  echo "Ray cluster up: $n nodes at $RAY_ADDRESS"
}
