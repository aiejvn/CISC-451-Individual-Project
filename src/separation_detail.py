"""separation_detail.py RUN_DIR... --out DIR

Uncertainty-separation detail for each (model, bench, signal), using the action-validity label
of analyze_uq_separation.py (valid admissible ALFWorld command / executable EAI plan; EAI tasks
the evaluator did not score are excluded):

  n valid / invalid, mean and median uncertainty per group, gap = mean(invalid) - mean(valid)
  with a 95% bootstrap CI (1000 resamples, seed 0), AUROC (invalid = positive), and selective
  validity: the valid-action rate among the lowest-uncertainty 80% / 50% of decisions.

Also histograms of log10(uncertainty) by group (CSV + one SVG per signal). Standard library only.
Writes separation_detail.{txt,json,csv}, separation_hist.csv, separation_hist_<signal>.svg.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_uq_separation as A  # noqa: E402

HIST_SIGNALS = ("uq_option", "uq_chosen", "ans_ent_mean", "se_entropy", "uq_verbal")
LOG_LO, LOG_HI, N_BINS = -8.0, 1.0, 18   # log10 bins; values below 1e-8 go to the first bin


def records(run_dir: Path):
    """Yield (model, bench, recs, labels) per decisions file, as analyze_uq_separation does."""
    ex = A.eai_executable(run_dir)
    for f in sorted(run_dir.glob("*_decisions.jsonl")):
        recs = [json.loads(line) for line in open(f)]
        if not recs:
            continue
        bench = recs[0]["bench"]
        if bench == "eai" and ex:
            recs = [r for r in recs if r["identifier"] in ex]
        yield run_dir.name, bench, recs, [A.label(r, ex) for r in recs]


def gap_ci(ok, bad, n=1000, seed=0):
    rng = random.Random(seed)
    gs = sorted(st.mean(rng.choices(bad, k=len(bad))) - st.mean(rng.choices(ok, k=len(ok))) for _ in range(n))
    return gs[int(0.025 * n)], gs[int(0.975 * n) - 1]


def selective(pairs, frac):
    s = sorted(pairs, key=lambda p: p[0])          # lowest uncertainty first; stable for ties
    k = max(1, int(frac * len(s)))
    return sum(c for _, c in s[:k]) / k


def detail(run_dirs):
    rows, hist = [], []
    for d in run_dirs:
        for model, bench, recs, lab in records(d):
            for sig in A.SIGNALS:
                pairs = [(r[sig], c) for r, c in zip(recs, lab) if r.get(sig) is not None]
                ok = [u for u, c in pairs if c]
                bad = [u for u, c in pairs if not c]
                if not ok or not bad:
                    continue
                lo, hi = gap_ci(ok, bad)
                a = A.auroc(bad, ok)
                rows.append(dict(model=model, bench=bench, signal=sig, n_valid=len(ok), n_invalid=len(bad),
                                 mean_valid=st.mean(ok), mean_invalid=st.mean(bad),
                                 median_valid=st.median(ok), median_invalid=st.median(bad),
                                 gap=st.mean(bad) - st.mean(ok), gap_ci_lo=lo, gap_ci_hi=hi,
                                 auroc=a, valid_all=len(ok) / len(pairs),
                                 valid_keep80=selective(pairs, 0.8), valid_keep50=selective(pairs, 0.5)))
                if sig in HIST_SIGNALS:
                    w = (LOG_HI - LOG_LO) / N_BINS
                    cnt = {True: [0] * N_BINS, False: [0] * N_BINS}
                    for u, c in pairs:
                        x = math.log10(u) if u > 0 else LOG_LO
                        cnt[c][min(N_BINS - 1, max(0, int((x - LOG_LO) / w)))] += 1
                    for i in range(N_BINS):
                        hist.append(dict(model=model, bench=bench, signal=sig, log10_lo=LOG_LO + i * w,
                                         log10_hi=LOG_LO + (i + 1) * w, n_valid=cnt[True][i], n_invalid=cnt[False][i]))
    return rows, hist


def svg(hist, sig, path: Path):
    """Small multiples: one panel per (model, bench); bars = share of each group per log10 bin."""
    cells = sorted({(h["model"], h["bench"]) for h in hist if h["signal"] == sig})
    if not cells:
        return
    W, H, P = 300, 150, 30
    cols = 2
    rows_n = math.ceil(len(cells) / cols)
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{cols * W}" height="{rows_n * H + 30}" '
           f'font-family="sans-serif" font-size="10">',
           f'<text x="8" y="16" font-size="12">{sig}: share of valid (blue) / invalid (orange) decisions '
           f'per log10(uncertainty) bin</text>']
    for k, (m, b) in enumerate(cells):
        x0, y0 = (k % cols) * W, 30 + (k // cols) * H
        hs = [h for h in hist if h["signal"] == sig and h["model"] == m and h["bench"] == b]
        nv = sum(h["n_valid"] for h in hs) or 1
        ni = sum(h["n_invalid"] for h in hs) or 1
        bw = (W - 2 * P) / len(hs)
        out.append(f'<text x="{x0 + P}" y="{y0 + 12}">{m} {b} (valid {nv}, invalid {ni})</text>')
        out.append(f'<line x1="{x0 + P}" y1="{y0 + H - P}" x2="{x0 + W - P}" y2="{y0 + H - P}" stroke="#888"/>')
        for i, h in enumerate(hs):
            for j, (n, tot, col) in enumerate(((h["n_valid"], nv, "#3b6fb6"), (h["n_invalid"], ni, "#e07b39"))):
                hh = (H - 2 * P) * n / tot
                out.append(f'<rect x="{x0 + P + i * bw + j * bw / 2:.1f}" y="{y0 + H - P - hh:.1f}" '
                           f'width="{bw / 2:.1f}" height="{hh:.1f}" fill="{col}"/>')
        for i in range(0, len(hs) + 1, 6):
            out.append(f'<text x="{x0 + P + i * bw:.1f}" y="{y0 + H - P + 12}" text-anchor="middle">'
                       f'1e{LOG_LO + i * (LOG_HI - LOG_LO) / N_BINS:.0f}</text>')
    out.append("</svg>")
    path.write_text("\n".join(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows, hist = detail(args.runs)
    for name, data in (("separation_detail.csv", rows), ("separation_hist.csv", hist)):
        with open(args.out / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()} for r in data)
    json.dump(rows, open(args.out / "separation_detail.json", "w"), indent=1)
    lines = ["model    bench     signal           n_ok n_bad  mean_ok  mean_bad   med_ok  med_bad     gap  gap 95% CI"
             "           AUROC  valid%  keep80%  keep50%"]
    for r in rows:
        lines.append(f"{r['model']:8s} {r['bench']:9s} {r['signal']:15s} {r['n_valid']:5d} {r['n_invalid']:5d} "
                     f"{r['mean_valid']:8.4f} {r['mean_invalid']:8.4f} {r['median_valid']:8.4f} {r['median_invalid']:8.4f} "
                     f"{r['gap']:+.4f} [{r['gap_ci_lo']:+.4f},{r['gap_ci_hi']:+.4f}] {r['auroc']:.3f}  "
                     f"{100 * r['valid_all']:5.1f}   {100 * r['valid_keep80']:5.1f}    {100 * r['valid_keep50']:5.1f}")
    (args.out / "separation_detail.txt").write_text("\n".join(lines) + "\n")
    for sig in HIST_SIGNALS:
        svg(hist, sig, args.out / f"separation_hist_{sig}.svg")
    print(f"separation detail: {len(rows)} rows -> {args.out}")


if __name__ == "__main__":
    main()
