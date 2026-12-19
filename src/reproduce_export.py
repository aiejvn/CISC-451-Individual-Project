"""reproduce.py: recompute every derived eval and training number in this export from its raw files.

    python3 reproduce.py            # CPU only, standard library only, a few minutes
    python3 reproduce.py --out DIR  # default: ./reproduced

Raw inputs (all inside this export):
  evals/round{1,2}/<model>/*_decisions.jsonl   one record per decision (UQ signals, command/plan, admissible)
  evals/round{1,2}/<model>/eai_eval/**/error_info.json, logs/action_sequencing_eval_*.log   eai-eval per-task output
  evals/round2/<model>/alfworld_*_episodes.jsonl   per-episode ALFWorld outcome
  training/steps*/metrics.jsonl, training/rollouts/<step>.jsonl   per-step metrics, every rollout

Outputs (in --out), and the check against the shipped copies:
  evals/round2/uq_separation_{action,decision}.{txt,json}        == evals/round2/ (shipped)
  evals/round2/uq_separation_{action,decision}_base_vs_563.json  == evals/round2/ (shipped)
  evals/round1/uq_separation_{action,decision}.{txt,json}        (new; round 1 shipped only per-model summaries)
  evals/round{1,2}/separation_detail.{txt,json,csv}, separation_hist.csv, separation_hist_<signal>.svg
  evals/task_results.{csv,md}       decisions, valid-action rate, ALFWorld wins, EAI scored/executable/success,
                                    malformed tool calls; decision counts checked against *_summary.json
  training/metrics_every10.csv      == training/metrics_every10.csv (shipped)
  VERIFY.txt                        PASS/FAIL per check; exit code 1 if any check fails
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import statistics as st
import subprocess
import sys
import time
from pathlib import Path

E = Path(__file__).resolve().parent
SRC = E / "code" / "src"
sys.path.insert(0, str(SRC))
import analyze_uq_separation as A  # noqa: E402
import join_eai_success as J  # noqa: E402


ROUNDS = {"round1": ["base", "step200"], "round2": ["base", "step375", "step563"]}


def run_analysis(rnd: str, out: Path) -> dict:
    """Same command the eval pipeline ran (analyze_uq_separation.py), on the shipped raw files."""
    dirs = [str(E / "evals" / rnd / m) for m in ROUNDS[rnd]]
    res = {}
    for lab in ("action", "decision"):
        js = out / f"uq_separation_{lab}.json"
        txt = subprocess.run([sys.executable, str(SRC / "analyze_uq_separation.py"), *dirs, "--label", lab,
                              "--json", str(js)], capture_output=True, text=True, check=True).stdout
        (out / f"uq_separation_{lab}.txt").write_text(txt)
        res[lab] = json.loads(js.read_text())
        if rnd == "round2":  # the preliminary 2-model report is the same analysis on a subset
            sub = {k: v for k, v in res[lab].items() if k in ("base", "step563")}
            (out / f"uq_separation_{lab}_base_vs_563.json").write_text(json.dumps(sub, indent=2))
    return res


def task_results(rnd: str):
    rows = []
    for m in ROUNDS[rnd]:
        d = E / "evals" / rnd / m
        ex = A.eai_executable(d)
        logs = sorted(d.glob("logs/action_sequencing_eval_*.log"))
        eai_log = J.parse_log(logs[-1]) if logs else {}
        for f in sorted(d.glob("*_decisions.jsonl")):
            recs = [json.loads(line) for line in open(f)]
            bench = recs[0]["bench"]
            row = dict(round=rnd, model=m, bench=bench, n_decisions=len(recs),
                       **{f"dec_{k}": sum(r.get("decision") == k for r in recs) for k in "ABCD"},
                       malformed_tool_calls=sum(r.get("decision") == "B" and not (r.get("command") or r.get("plan"))
                                                for r in recs))
            if bench == "alfworld":
                row["valid_action_pct"] = round(100 * sum(A.label(r, ex) for r in recs) / len(recs), 1)
                eps = {}
                for r in recs:
                    eps[(r.get("shard", 0), r["episode"])] = eps.get((r.get("shard", 0), r["episode"]), False) or bool(r.get("episode_won"))
                epf = list(d.glob("alfworld_*_episodes.jsonl"))
                if epf:  # per-episode file (round 2) also covers episodes that ended before any decision
                    e = [json.loads(line) for line in open(epf[0])]
                    row.update(episodes=len(e), won=sum(bool(x["success"]) for x in e))
                else:
                    row.update(episodes=len(eps), won=sum(eps.values()))
            else:
                scored = [r for r in recs if r["identifier"] in ex]
                row.update(valid_action_pct=round(100 * sum(A.label(r, ex) for r in scored) / len(scored), 1) if scored else None,
                           tasks=len(recs), eai_scored=len(ex), eai_executable=sum(ex.values()),
                           eai_success=sum(bool(eai_log.get(r["identifier"], {}).get("success")) for r in recs),
                           eai_success_pct_of_all=round(100 * sum(bool(eai_log.get(r["identifier"], {}).get("success"))
                                                                  for r in recs) / len(recs), 1))
            summ = list(d.glob(f"{bench}_*_summary.json"))
            row["_summary_counts"] = json.load(open(summ[0])).get("decision_counts") if summ else None
            rows.append(row)
    return rows


def metrics_every10() -> list[dict]:
    """Same computation as make_export.sh (one row per 10 steps)."""
    T = E / "training"
    met = {}
    for f, lo, hi in (("steps001-200", 1, 200), ("steps201-563", 201, 10 ** 9)):
        for line in open(T / f / "metrics.jsonl"):
            r = json.loads(line)
            if lo <= r["step"] <= hi:
                met[r["step"]] = r["data"]

    def loops(o):
        t = o[-600:]
        for k in range(1, 40):
            u = t[-k:]
            if u.strip() and t.count(u) * k > 0.8 * len(t):
                return True
        return False

    def drift(o):
        o2 = re.sub(r"<tool_response>.*?</tool_response>", "", o, flags=re.S)
        segs = re.split(r"user\n", o2)
        return any(re.search(r"[\u4e00-\u9fff]", s.split("assistant\n", 1)[-1] if i else s) for i, s in enumerate(segs))

    rows = []
    for a in range(1, max(met) + 1, 10):
        S = [s for s in range(a, a + 10) if s in met]
        n = lp = dr = 0
        for s in S:
            for line in open(T / "rollouts" / f"{s}.jsonl"):
                o = json.loads(line)["output"]
                n += 1
                lp += loops(o)
                dr += drift(o)
        m = lambda k: round(st.mean(met[s][k] for s in S), 4)  # noqa: E731
        rows.append(dict(steps=f"{S[0]}-{S[-1]}", reward=m("critic/score/mean"), entropy=m("actor/entropy"),
                         response_len=m("response_length/mean"), capped_share=m("response_length/clip_ratio"),
                         loop_share=round(lp / n, 4), drift_share=round(dr / n, 4), kl_loss=m("actor/kl_loss"),
                         step_seconds=m("timing_s/step"), n_outputs=n))
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=E / "reproduced")
    ap.add_argument("--skip-training", action="store_true", help="skip metrics_every10 (reads 563 rollout files)")
    args = ap.parse_args()
    out, t0, checks = args.out, time.time(), []

    def check(name, ok, detail=""):
        checks.append((name, ok, detail))
        print(f"  {'PASS' if ok else 'FAIL'}  {name} {detail}")

    for rnd in ROUNDS:
        o = out / "evals" / rnd
        o.mkdir(parents=True, exist_ok=True)
        print(f"[{rnd}] UQ separation (analyze_uq_separation.py) ...")
        res = run_analysis(rnd, o)
        for lab in res:
            for suffix in ("", "_base_vs_563"):
                shipped = E / "evals" / rnd / f"uq_separation_{lab}{suffix}.json"
                if shipped.exists():
                    mine = json.loads((o / shipped.name).read_text())
                    check(f"{rnd}/{shipped.name}", mine == json.loads(shipped.read_text()))
        print(f"[{rnd}] separation detail ...")
        subprocess.run([sys.executable, str(SRC / "separation_detail.py"),
                        *[str(E / "evals" / rnd / m) for m in ROUNDS[rnd]], "--out", str(o)],
                       check=True, capture_output=True)
        rows = json.loads((o / "separation_detail.json").read_text())
        # every AUROC in the detail table must equal the main analysis's
        a = {(m, b, s): v["auroc"] for m, rep in res["action"].items() for b, r in rep.items()
             for s, v in r.items() if isinstance(v, dict) and "auroc" in v}
        bad = [r for r in rows if round(r["auroc"], 4) != a.get((r["model"], r["bench"], r["signal"]))]
        check(f"{rnd} separation_detail AUROC == uq_separation_action", not bad, f"({len(rows)} rows)")

    print("[evals] task results ...")
    tr = task_results("round1") + task_results("round2")
    for r in tr:
        s = r.pop("_summary_counts")
        if s is not None:
            check(f"{r['round']}/{r['model']}/{r['bench']} decision counts == summary.json",
                  all(r[f"dec_{k}"] == s.get(k, 0) for k in "ABCD"))
    keys = sorted({k for r in tr for k in r}, key=lambda k: list(tr[-1]).index(k) if k in tr[-1] else 99)
    tr = [{k: r.get(k, "") for k in keys} for r in tr]
    write_csv(out / "evals" / "task_results.csv", tr)
    md = ["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)] + \
         ["| " + " | ".join(str(r[k]) for k in keys) + " |" for r in tr]
    (out / "evals" / "task_results.md").write_text("\n".join(md) + "\n")

    if not args.skip_training:
        print("[training] metrics_every10 from metrics.jsonl + 563 rollout files ...")
        (out / "training").mkdir(parents=True, exist_ok=True)
        rows = metrics_every10()
        write_csv(out / "training" / "metrics_every10.csv", rows)
        shipped = (E / "training" / "metrics_every10.csv").read_text()
        check("training/metrics_every10.csv", (out / "training" / "metrics_every10.csv").read_text() == shipped,
              f"({len(rows)} rows)")

    n_fail = sum(not ok for _, ok, _ in checks)
    (out / "VERIFY.txt").write_text("".join(f"{'PASS' if ok else 'FAIL'}  {n} {d}\n" for n, ok, d in checks) +
                                    f"\n{len(checks) - n_fail}/{len(checks)} checks passed in {time.time() - t0:.0f} s\n")
    print(f"\n{len(checks) - n_fail}/{len(checks)} checks passed in {time.time() - t0:.0f} s -> {out}")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
