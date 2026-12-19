"""Progress report for a 1-GPU TRUST run: training metrics, step timing, GPU/CPU use, judge health.

  python src/train_progress.py outputs/runs/<job>-1gpu-<tag>            # last 10 steps
  python src/train_progress.py <run_dir> --window 10 --total 576
  python src/train_progress.py <run_dir> --keys 'reward_extra|uq'       # also show matching keys

Reads files the launcher (resume/train_1gpu.sbatch) writes and copies into the run dir every 30 s:
metrics.jsonl (verl file logger, one record per step), gpu_mem.csv (nvidia-smi), cpu.csv
(src/cpu_trace.py), judge_calls.jsonl (judge_call_log). Any of them may be missing.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import statistics as st
import time
from datetime import datetime
from pathlib import Path

TRAIN_KEYS = [
    ("critic/score/mean", "reward score"),
    ("critic/rewards/mean", "reward (after KL)"),
    ("response_length/mean", "response tokens"),
    ("response_length/clip_ratio", "responses at length cap"),
    ("num_turns/mean", "turns per trajectory"),
    ("actor/entropy", "entropy"),
    ("actor/pg_loss", "pg loss"),
    ("actor/grad_norm", "grad norm"),
    ("actor/pg_clipfrac", "PPO clip fraction"),
    ("actor/ppo_kl", "PPO KL"),
    ("rollout_corr/rollout_is_veto_fraction", "IS veto fraction"),
    ("rollout_corr/rollout_is_catastrophic_token_fraction", "catastrophic token fraction"),
    ("training/rollout_actor_probs_pearson_corr", "rollout/actor prob Pearson"),
    ("training/rollout_probs_diff_mean", "rollout/actor prob diff"),
    ("perf/throughput", "throughput (tok/s/GPU)"),
    ("perf/max_memory_allocated_gb", "actor peak alloc (GB)"),
]


def load_metrics(path: Path) -> list[dict]:
    recs = []
    if not path.exists():
        return recs
    for line in path.read_text().splitlines():
        try:
            recs.append(json.loads(line))
        except json.JSONDecodeError:
            pass  # a line being copied mid-write
    by_step = {}
    for r in recs:
        by_step.setdefault(r["step"], {"step": r["step"], "t": r.get("t"), "data": {}})["data"].update(r["data"])
    return [by_step[k] for k in sorted(by_step)]


def mean(xs):
    xs = [x for x in xs if isinstance(x, (int, float))]
    return st.fmean(xs) if xs else None


def fmt(x, nd=3):
    if x is None:
        return "-"
    if abs(x) >= 1000:
        return f"{x:,.0f}"
    if abs(x) >= 10:
        return f"{x:.1f}"
    return f"{x:.{nd}f}"


def hms(s):
    s = int(s)
    d, s = divmod(s, 86400)
    h, s = divmod(s, 3600)
    m, _ = divmod(s, 60)
    return (f"{d}d " if d else "") + f"{h}h{m:02d}m"


def read_csv_window(path: Path, t0: float, t1: float, parse_t):
    rows = []
    if not path.exists():
        return rows
    with open(path) as f:
        for row in csv.reader(f):
            try:
                t = parse_t(row[0])
            except (ValueError, IndexError):
                continue
            if t0 <= t <= t1:
                rows.append(row)
    return rows


def num(s):
    m = re.search(r"[-\d.]+", s)
    return float(m.group()) if m else None


def smi_time(s):
    return datetime.strptime(s.strip(), "%Y/%m/%d %H:%M:%S.%f").timestamp()


def resources(run: Path, t0: float, t1: float) -> list[str]:
    out = []
    g = read_csv_window(run / "gpu_mem.csv", t0, t1, smi_time)
    if g:
        util = [num(r[2]) for r in g]
        mem = [num(r[1]) / 1024 for r in g]
        pw = [num(r[3]) for r in g if len(r) > 3 and num(r[3]) is not None]
        busy = sum(u >= 50 for u in util) / len(util)
        out.append(
            f"GPU  util mean {mean(util):.0f}% (≥50% for {busy:.0%} of samples), "
            f"mem max {max(mem):.1f} GiB / mean {mean(mem):.1f}"
            + (f", power mean {mean(pw):.0f} W" if pw else "")
        )
    c = read_csv_window(run / "cpu.csv", t0, t1, float)
    if c:
        pct = [float(r[1]) for r in c]
        out.append(
            f"CPU  mean {mean(pct):.0f}% / max {max(pct):.0f}% of {c[-1][4]} cores, "
            f"load1 max {max(float(r[2]) for r in c):.1f}, host RAM max {max(float(r[3]) for r in c):.0f} GiB"
            + (f", container RAM max {max(float(r[7]) for r in c if len(r) > 7 and r[7]):.0f} of {c[-1][8]} GiB"
               if any(len(r) > 8 and r[7] for r in c) else "")
        )
        pid = [int(r[5]) for r in c if len(r) > 6 and r[5].isdigit()]
        if pid:
            out.append(f"pids max {max(pid)} of {c[-1][6]} (processes + threads; the container cap)")
    return out or ["(no resource traces yet)"]


def judge(run: Path, t0: float, t1: float) -> list[str]:
    p = run / "judge_calls.jsonl"
    if not p.exists():
        return ["(no judge log)"]
    kinds: dict[str, list[dict]] = {}
    for line in p.read_text().splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if t0 <= (r.get("t") or 0) <= t1:
            kinds.setdefault(r["kind"], []).append(r)
    out = []
    for k, rs in sorted(kinds.items()):
        n = len(rs)
        comp = sorted(r["completion_tokens"] for r in rs if r.get("completion_tokens") is not None)
        p99 = comp[min(len(comp) - 1, int(0.99 * len(comp)))] if comp else None
        length = sum(r.get("finish_reason") == "length" for r in rs) / n
        jf = sum(r.get("json_ok") is False for r in rs) / n
        err = sum(r.get("json_ok") is None and r.get("error") is not None for r in rs) / n
        out.append(
            f"{k:<7} {n:>6} calls  out-tokens p50 {comp[len(comp) // 2] if comp else '-'} p99 {p99 or '-'}  "
            f"hit cap {length:.1%}  JSON fail {jf:.1%}  net errors {err:.1%}"
        )
    return out or ["(no judge calls in this window)"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--window", type=int, default=10)
    ap.add_argument("--total", type=int, help="total training steps (default: from train.log)")
    ap.add_argument("--keys", help="regex: also show metric keys matching it")
    a = ap.parse_args()
    run = a.run_dir

    steps = load_metrics(run / "metrics.jsonl")
    if not steps:
        print(f"no steps logged yet in {run / 'metrics.jsonl'}")
        return
    total = a.total
    if total is None and (run / "train.log").exists():
        m = re.findall(r"[Tt]otal training steps:?\s*(\d+)", (run / "train.log").read_text(errors="replace"))
        total = int(m[-1]) if m else None

    win = steps[-a.window:]
    first = steps[: a.window]
    last = steps[-1]["step"]
    step_s = [s["data"].get("timing_s/step") for s in win]
    ms = mean(step_s)
    t_first = steps[0]["t"] - (steps[0]["data"].get("timing_s/step") or 0)
    elapsed = (steps[-1]["t"] or time.time()) - t_first
    head = f"=== step {last}" + (f"/{total} ({last / total:.1%})" if total else "")
    head += f" | elapsed {hms(elapsed)}"
    if ms:
        head += f" | {ms / 60:.1f} min/step (last {len(win)})"
        if total:
            head += f" | ETA {hms(ms * (total - last))}"
    print(head + " ===")

    print(f"\nTraining: mean over steps {win[0]['step']}-{last}" + (f"   [steps {first[0]['step']}-{first[-1]['step']}]" if len(steps) > a.window else ""))
    keys = list(TRAIN_KEYS)
    if a.keys:
        rx = re.compile(a.keys)
        seen = {k for k, _ in keys}
        keys += [(k, k) for k in sorted({k for s in win for k in s["data"]}) if rx.search(k) and k not in seen]
    for k, label in keys:
        v = mean(s["data"].get(k) for s in win)
        if v is None:
            continue
        ref = mean(s["data"].get(k) for s in first) if len(steps) > a.window else None
        print(f"  {label:<30} {fmt(v):>10}" + (f"   [{fmt(ref)}]" if ref is not None else ""))

    tk = sorted({k for s in win for k in s["data"] if k.startswith("timing_s/")})
    tv = [(k[9:], mean(s["data"].get(k) for s in win)) for k in tk]
    tv = [(k, v) for k, v in tv if v is not None]
    tv.sort(key=lambda kv: -kv[1])
    print("\nSeconds per step: " + " | ".join(f"{k} {v:.0f}" for k, v in tv[:10]))

    val = {k: v for s in steps for k, v in s["data"].items() if k.startswith("val-")}
    if val:
        vstep = max(s["step"] for s in steps if any(k.startswith("val-") for k in s["data"]))
        print(f"\nValidation (step {vstep}): " + ", ".join(f"{k}={fmt(v)}" for k, v in sorted(val.items())[:8]))

    t1 = steps[-1]["t"] or time.time()
    t0 = (win[0]["t"] or t1) - (win[0]["data"].get("timing_s/step") or 0)
    print(f"\nResources over steps {win[0]['step']}-{last}:")
    for line in resources(run, t0, t1):
        print("  " + line)
    print("Judge calls over the same window:")
    for line in judge(run, t0, t1):
        print("  " + line)


if __name__ == "__main__":
    main()
