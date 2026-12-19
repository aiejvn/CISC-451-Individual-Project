"""Sample machine-wide CPU and RAM use to a CSV until killed.

  python src/cpu_trace.py out.csv [interval_s]

Columns: unix time, CPU busy % over all cores (from /proc/stat deltas), 1-min load average,
RAM used in GiB (MemTotal - MemAvailable; host-wide, includes other tenants), pids (processes +
threads) in this cgroup against its limit, and this cgroup's memory (memory.current) against its
limit (memory.max), which is what the OOM killer acts on. One flushed line per sample.
"""
import os
import sys
import time


def cpu_times():
    with open("/proc/stat") as f:
        v = [int(x) for x in f.readline().split()[1:]]
    idle = v[3] + v[4]  # idle + iowait
    return sum(v), idle


def mem_used_gib():
    m = {}
    with open("/proc/meminfo") as f:
        for line in f:
            k, v = line.split(":", 1)
            m[k] = int(v.split()[0])
    return (m["MemTotal"] - m["MemAvailable"]) / 2**20


def pids():
    for d in ("/sys/fs/cgroup", "/sys/fs/cgroup/pids"):
        try:
            cur = open(f"{d}/pids.current").read().strip()
            mx = open(f"{d}/pids.max").read().strip()
            return cur, mx
        except OSError:
            continue
    return "", ""


def cgroup_mem_gib():
    try:
        cur = int(open("/sys/fs/cgroup/memory.current").read()) / 2**30
        mx = open("/sys/fs/cgroup/memory.max").read().strip()
        return f"{cur:.1f}", (f"{int(mx) / 2**30:.1f}" if mx != "max" else "")
    except (OSError, ValueError):
        return "", ""


def main():
    path = sys.argv[1]
    every = float(sys.argv[2]) if len(sys.argv) > 2 else 5.0
    with open(path, "a") as out:
        if out.tell() == 0:
            out.write("t,cpu_pct,load1,mem_used_gib,ncpu,pids,pids_max,cg_mem_gib,cg_mem_max_gib\n")
        prev = cpu_times()
        while True:
            time.sleep(every)
            cur = cpu_times()
            dt, di = cur[0] - prev[0], cur[1] - prev[1]
            prev = cur
            pct = 100.0 * (1 - di / dt) if dt else 0.0
            out.write(f"{time.time():.1f},{pct:.1f},{os.getloadavg()[0]:.2f},{mem_used_gib():.1f},{os.cpu_count()},{','.join(pids())},{','.join(cgroup_mem_gib())}\n")
            out.flush()


if __name__ == "__main__":
    main()
