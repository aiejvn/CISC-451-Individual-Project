"""reproduce.py: rebuild the report's evaluation results from the raw records in data/evals/.

    python3 src/reproduce.py            # CPU only, about a minute
    python3 src/reproduce.py --out DIR  # default: ./reproduced

Inputs, per agent directory data/evals/{base-outcome-only,final-TRUST}/:
  *_decisions.jsonl          one record per decision (UQ signals, command/plan, admissible)
  alfworld_*_episodes.jsonl  per-episode ALFWorld outcome
  eai_eval/**/error_info.json, logs/action_sequencing_eval_*.log   EAI evaluator per-task output

Outputs (in --out):
  uq_separation_{action,decision}.{txt,json}  AUROC of each uncertainty signal as a detector of invalid actions /
                                              wrong decisions, with 95% bootstrap CIs (analyze_uq_separation.py)
  separation_detail.{txt,json,csv}, separation_hist*   per-signal means, medians, selective validity (K50)
  task_results.{csv,md}       decisions, valid-action rate, ALFWorld wins, EAI scored/executable/success
  tables/, images/            the report's generated tables and figure (make_figures.py; needs matplotlib)
  paper_numbers.txt           every result quoted in the report's text (paper_numbers.py)
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
E = ROOT / "data" / "evals"
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))
import analyze_uq_separation as A  # noqa: E402
import join_eai_success as J  # noqa: E402

MODELS = ["base-outcome-only", "final-TRUST"]


def run(script: str, *args: str, out: Path | None = None) -> None:
    """Run a script in src/; write its stdout to out if given."""
    r = subprocess.run([sys.executable, str(SRC / script), *args], check=True,
                       capture_output=out is not None, text=True)
    if out is not None:
        out.write_text(r.stdout)


def task_results():
    rows = []
    for m in MODELS:
        d = E / m
        ex = A.eai_executable(d)
        logs = sorted(d.glob("logs/action_sequencing_eval_*.log"))
        eai_log = J.parse_log(logs[-1]) if logs else {}
        for f in sorted(d.glob("*_decisions.jsonl")):
            recs = [json.loads(line) for line in open(f)]
            bench = recs[0]["bench"]
            row = dict(model=m, bench=bench, n_decisions=len(recs),
                       **{f"dec_{k}": sum(r.get("decision") == k for r in recs) for k in "ABCD"},
                       malformed_tool_calls=sum(r.get("decision") == "B" and not (r.get("command") or r.get("plan"))
                                                for r in recs))
            if bench == "alfworld":
                row["valid_action_pct"] = round(100 * sum(A.label(r, ex) for r in recs) / len(recs), 1)
                # the per-episode file also covers episodes that ended before any decision
                e = [json.loads(line) for line in open(next(d.glob("alfworld_*_episodes.jsonl")))]
                row.update(episodes=len(e), won=sum(bool(x["success"]) for x in e))
            else:
                scored = [r for r in recs if r["identifier"] in ex]
                row.update(valid_action_pct=round(100 * sum(A.label(r, ex) for r in scored) / len(scored), 1) if scored else None,
                           tasks=len(recs), eai_scored=len(ex), eai_executable=sum(ex.values()),
                           eai_success=sum(bool(eai_log.get(r["identifier"], {}).get("success")) for r in recs),
                           eai_success_pct_of_all=round(100 * sum(bool(eai_log.get(r["identifier"], {}).get("success"))
                                                                  for r in recs) / len(recs), 1))
            rows.append(row)
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT / "reproduced")
    out = ap.parse_args().out
    sys.stdout.reconfigure(line_buffering=True)  # keep our progress lines in order with the scripts' output
    out.mkdir(parents=True, exist_ok=True)
    dirs = [str(E / m) for m in MODELS]

    print("uncertainty separation ...")
    for lab in ("action", "decision"):
        run("analyze_uq_separation.py", *dirs, "--label", lab, "--json", str(out / f"uq_separation_{lab}.json"),
            out=out / f"uq_separation_{lab}.txt")
    run("separation_detail.py", *dirs, "--out", str(out))

    print("task results ...")
    tr = task_results()
    keys = sorted({k for r in tr for k in r}, key=lambda k: list(tr[-1]).index(k) if k in tr[-1] else 99)
    tr = [{k: r.get(k, "") for k in keys} for r in tr]
    write_csv(out / "task_results.csv", tr)
    md = ["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)] + \
         ["| " + " | ".join(str(r[k]) for k in keys) + " |" for r in tr]
    (out / "task_results.md").write_text("\n".join(md) + "\n")

    print("tables and figure ...")
    if importlib.util.find_spec("matplotlib"):
        run("make_figures.py", "--reproduced", str(out))
    else:
        print("  skipped: matplotlib is not installed (pip install -r requirements.txt)")

    print("results quoted in the text ...")
    run("paper_numbers.py", "--reproduced", str(out), out=out / "paper_numbers.txt")
    print(f"done -> {out}")


if __name__ == "__main__":
    main()
