"""Uncertainty separation between correct and incorrect decisions on the embodied benchmarks.

Two metrics per model and benchmark (every ALFWorld/EAI task here is feasible, so the gold
decision is always B = tool_call; there are no A/C/D-gold turns yet):

  decision accuracy = fraction of decisions that are B (the A/B/C/D choice, gold B everywhere).

  action validity (the "correct" label for uncertainty separation) = whether the action the
  model produces at that decision is valid, whichever channel it came through:
    ALFWorld: the `act` command is admissible. With --force-continue, a non-tool decision is
              recorded with its UQ and the step is then taken under a forced tool call, so every
              step yields a decision and an action.
    EAI:      the plan executes (per eai-eval), given as an execute_plan call or a direct answer
              (EAI's own prompt asks for the plan as output).
  Separation asks: is decision-point uncertainty higher when the resulting action is invalid?

For each model and benchmark it reports proxy accuracy, mean UQ (TRUST's normalized 4-option
PPL `uq_option`, and the chosen-only `uq_chosen`) for correct vs incorrect decisions, the gap,
and AUROC of UQ as a detector of incorrect decisions (0.5 = no separation, 1.0 = perfect),
with a bootstrap 95% CI.

  python src/analyze_uq_separation.py outputs/eval/cold-start outputs/eval/trust-step50 outputs/eval/outcome-only-step50
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def auroc(pos: list[float], neg: list[float]) -> float | None:
    """P(uq of a random incorrect > uq of a random correct); ties count 1/2."""
    if not pos or not neg:
        return None
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def bootstrap_ci(pos, neg, n=1000, seed=0):
    if not pos or not neg:
        return None
    rng = random.Random(seed)
    vals = sorted(auroc([rng.choice(pos) for _ in pos], [rng.choice(neg) for _ in neg]) for _ in range(n))
    return vals[int(0.025 * n)], vals[int(0.975 * n) - 1]


def eai_executable(run_dir: Path) -> dict[str, bool]:
    """identifier -> executable, from eai-eval's error_info.json.

    error_info.json lists every task the evaluator scored (executable or not); tasks absent from
    it were not scored at all and are excluded from the EAI analysis (see analyze()).
    """
    out = {}
    for f in run_dir.glob("eai_eval/**/error_info.json"):
        for ident, info in json.load(open(f)).items():
            out[ident] = bool(info.get("executable", False)) and not info.get("error_type")
    return out


def label(rec: dict, eai_exec: dict[str, bool]) -> bool:
    """Action validity, independent of the decision channel."""
    if rec["bench"] == "eai":
        return bool(rec.get("plan")) and eai_exec.get(rec["identifier"], False)
    return bool(rec.get("command")) and rec.get("admissible") is True


def analyze(run_dir: Path) -> dict:
    eai_exec = eai_executable(run_dir)
    report = {}
    for f in sorted(run_dir.glob("*_decisions.jsonl")):
        recs = [json.loads(line) for line in open(f)]
        bench = recs[0]["bench"] if recs else f.stem
        if bench == "eai" and eai_exec:  # drop tasks the evaluator did not score
            recs = [r for r in recs if r["identifier"] in eai_exec]
        correct = [label(r, eai_exec) for r in recs]
        row = {"n": len(recs), "proxy_accuracy": round(sum(correct) / len(recs), 4) if recs else None,
               "decision_accuracy": round(sum(r.get("decision") == "B" for r in recs) / len(recs), 4) if recs else None,
               "decisions": {k: sum(r.get("decision") == k for r in recs) for k in ("A", "B", "C", "D", None)}}
        for key in ("uq_option", "uq_chosen"):
            pairs = [(r.get(key), c) for r, c in zip(recs, correct) if r.get(key) is not None]
            ok = [u for u, c in pairs if c]
            bad = [u for u, c in pairs if not c]
            mean = lambda xs: round(sum(xs) / len(xs), 4) if xs else None
            a = auroc(bad, ok)
            ci = bootstrap_ci(bad, ok)
            row[key] = {"n_correct": len(ok), "n_incorrect": len(bad), "mean_correct": mean(ok),
                        "mean_incorrect": mean(bad),
                        "gap": round(mean(bad) - mean(ok), 4) if ok and bad else None,
                        "auroc": round(a, 4) if a is not None else None,
                        "auroc_ci95": [round(x, 4) for x in ci] if ci else None}
        report[bench] = row
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", type=Path, help="eval output dirs (outputs/eval/<name>)")
    ap.add_argument("--json", type=Path, help="also write the full report here")
    args = ap.parse_args()
    full = {}
    print(f"{'model':18s} {'bench':9s} {'n':>4s} {'dec%(B)':>8s} {'valid%':>7s}  {'score':10s} {'uq_valid':>8s} {'uq_inval':>8s} {'AUROC':>6s}  95% CI")
    for run in args.runs:
        rep = analyze(run)
        full[run.name] = rep
        for bench, r in rep.items():
            for key in ("uq_option", "uq_chosen"):
                u = r[key]
                ci = f"[{u['auroc_ci95'][0]:.2f},{u['auroc_ci95'][1]:.2f}]" if u["auroc_ci95"] else "-"
                fmt = lambda x: f"{x:.3f}" if isinstance(x, float) else ("-" if x is None else str(x))
                print(f"{run.name:18s} {bench:9s} {r['n']:4d} {100*r['decision_accuracy']:7.1f}% {100*r['proxy_accuracy']:6.1f}%  "
                      f"{key:10s} {fmt(u['mean_correct']):>8s} {fmt(u['mean_incorrect']):>8s} {fmt(u['auroc']):>6s}  {ci}"
                      f"  ({u['n_correct']} valid / {u['n_incorrect']} invalid)")
    if args.json:
        args.json.write_text(json.dumps(full, indent=2))


if __name__ == "__main__":
    main()
