"""The report's generated figure (Fig. fig:auroc) and tables (Tables tab:main, tab:signals_res, tab:dec_auroc, tab:alfworld_games, tab:eai_tasks).

Reads the raw records in data/ and the derived files that src/reproduce.py writes to reproduced/, and writes
reproduced/images/auroc_signals.png and reproduced/tables/{main_results,signals,decision_auroc,alfworld_games,eai_tasks}.tex. The .tex files hold only
each table's tabular block (the computed content); the caption, label and layout are the report's own and are not
generated. Normally run by src/reproduce.py; needs matplotlib.

  python3 src/make_figures.py [--data data] [--reproduced reproduced]
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
PREVIEW: Path | None = None  # --preview DIR: also write PNGs there

# Reference categorical palette (light mode), fixed order: slot 1 = final model, slot 2 = base.
BLUE, ORANGE, GRAY, INK, MUTED = "#2a78d6", "#eb6834", "#8a8984", "#0b0b0b", "#52514e"
MODELS = [("base-outcome-only", "Base", ORANGE, "o"), ("final-TRUST", "TRUST", BLUE, "s")]
AUROC_LEGEND = {"base-outcome-only": "Baseline (outcome-only GRPO)", "final-TRUST": "TRUST + GRPO"}
SIGNALS = [  # key, label, family
    ("uq_option", r"UQ$_\mathrm{opt}$", "Decision (TRUST)"),
    ("uq_chosen", r"UQ$_\mathrm{ch}$", "Decision (TRUST)"),
    ("ans_nll_mean", "NLL", "Token"),
    ("ans_ent_mean", "Ent-mean", "Token"),
    ("ans_ent_max", "Ent-max", "Token"),
    ("se_entropy", "Semantic entropy", "Sampling"),
    ("sample_disagree", "Disagreement", "Sampling"),
    ("letter_entropy", "Decision entropy", "Sampling"),
    ("uq_verbal", "Verbal", "Verbalized"),
]
BENCHES = [("alfworld", "ALFWorld"), ("eai", "EAI VirtualHome")]

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": "#e4e3df", "grid.linewidth": 0.5, "axes.axisbelow": True,
    "lines.linewidth": 1.4, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})


def fig_auroc(out: Path, sep: dict):
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.5), sharey=True)
    n = len(SIGNALS)
    for ax, (bench, title) in zip(axes, BENCHES):
        for j, (m, label, color, marker) in enumerate(MODELS):
            off = -0.17 if j == 0 else 0.17
            for i, (key, _, _) in enumerate(SIGNALS):
                u = sep[m][bench][key]
                if u["auroc"] is None:
                    continue
                y = n - 1 - i + off
                lo, hi = u["auroc_ci95"]
                ax.plot([lo, hi], [y, y], color=color, lw=1.2, solid_capstyle="round")
                ax.plot(u["auroc"], y, marker=marker, ms=4.5, color=color, mec="white", mew=0.6,
                        label=AUROC_LEGEND[m] if i == 0 else None, ls="none")
        ax.axvline(0.5, color=MUTED, lw=0.8, zorder=0)
        for b in (1.5, 4.5, 7.5):  # family separators (Verbal | Sampling | Token | Decision)
            ax.axhline(n - 1 - b + 0.0, color="#d0cfca", lw=0.5, zorder=0)
        ax.set_xlim(0.3, 1.0)
        ax.set_title(title, color=INK)
        ax.set_xlabel("AUROC for detecting invalid actions (95% CI)")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(n))
    axes[0].set_yticklabels([lab for _, lab, _ in SIGNALS][::-1])
    axes[0].text(0.505, n - 0.45, "chance", fontsize=6.5, color=MUTED)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout(w_pad=1.0)
    save(fig, out, "auroc_signals", fmt="png")
    plt.close(fig)


def save(fig, out: Path, name: str, fmt: str = "pdf"):
    # no timestamps, so regenerated figures are byte-identical
    meta = {"CreationDate": None} if fmt == "pdf" else {"Software": None}
    fig.savefig(out / f"{name}.{fmt}", metadata=meta, **({"dpi": 300} if fmt == "png" else {}))
    if PREVIEW:
        fig.savefig(PREVIEW / f"{name}.png", dpi=200)


# ---------------------------------------------------------------- tables
def pct(a, b):
    return f"{100 * a / b:.1f}\\%"


def alf_stats(run_dir: Path):
    eps = [json.loads(l) for f in glob.glob(str(run_dir / "alfworld_*_episodes.jsonl")) for l in open(f)]
    if not eps:
        return None
    recs = [r for e in eps for r in e["transcript"]]
    return {"episodes": len(eps), "won": sum(e["success"] for e in eps),
            "steps": sum(len(e["transcript"]) for e in eps) / len(eps),
            "max_steps": sum(len(e["transcript"]) >= 15 and not e["success"] for e in eps),
            "malformed_end": sum(not e["success"] and len(e["transcript"]) < 15
                                 and not e["transcript"][-1].get("command") for e in eps),
            "n": len(recs)}


def eai_stats(repro: Path, model: str):
    """EAI scored / executable / success counts, from the reproduced per-task results table."""
    for r in csv.DictReader(open(repro / "task_results.csv")):
        if (r["model"], r["bench"]) == (model, "eai"):
            return {"scored": int(r["eai_scored"]), "exec": int(r["eai_executable"]), "success": int(r["eai_success"])}
    raise KeyError(model)


def table_main(out: Path, root: Path, repro: Path, sep: dict):
    evals = root / "evals"
    lines = []
    for m, label, _, _ in MODELS:
        a, e = sep[m]["alfworld"], sep[m]["eai"]
        al, es = alf_stats(evals / m), eai_stats(repro, m)
        lines.append(" & ".join([
            label,
            f"{100 * a['decision_accuracy']:.1f}\\%", f"{100 * a['proxy_accuracy']:.1f}\\%",
            f"{al['steps']:.1f}", f"{al['won']}/{al['episodes']}",
            f"{100 * e['decision_accuracy']:.1f}\\%", pct(es["exec"], es["scored"]), pct(es["success"], es["scored"]),
        ]) + r" \\")
    body = "\n".join(lines)
    (out / "main_results.tex").write_text(rf"""\begin{{tabular}}{{@{{}}l|cccc|ccc@{{}}}}
\hline
 & \multicolumn{{4}}{{c|}}{{ALFWorld}} & \multicolumn{{3}}{{c}}{{EAI VirtualHome}} \\
Model & Decision & Valid & Steps & Won & Decision & Exec & SR \\
\hline
{body}
\hline
\end{{tabular}}
""")


def table_signals(out: Path, repro: Path, sep: dict):
    detail = {(r["model"], r["bench"], r["signal"]): r
              for r in csv.DictReader(open(repro / "separation_detail.csv"))}
    fmt = lambda x: f"{x:.2f}".replace("0.", ".", 1)
    lines, fam = [], None
    for key, lab, family in SIGNALS:
        if family != fam:
            lines.append(rf"\multicolumn{{8}}{{@{{}}l}}{{\emph{{{family}}}}} \\")
            fam = family
        cells = [lab]
        for bench, _ in BENCHES:
            for m, _, _, _ in MODELS:
                u = sep[m][bench][key]
                cells.append(fmt(u["auroc"]))
            d = detail[("final-TRUST", bench, key)]
            cells.append(f"{100 * float(d['valid_keep50']):.0f}")
        cost = sum(sep[m][b][key]["extra_s_per_decision"] for m, _, _, _ in MODELS for b, _ in BENCHES) / 4
        cells.append("0" if cost == 0 else f"{cost:.1f}")
        lines.append(" & ".join(cells) + r" \\")
    body = "\n".join(lines)
    (out / "signals.tex").write_text(rf"""\begin{{tabular}}{{@{{}}l|ccc|ccc|c@{{}}}}
\hline
 & \multicolumn{{3}}{{c|}}{{ALFWorld}} & \multicolumn{{3}}{{c|}}{{EAI}} & \\
Signal & B & T & K50 & B & T & K50 & Cost \\
\hline
{body}
\hline
\end{{tabular}}
""")


def table_decision_auroc(out: Path, repro: Path):
    """AUROC of TRUST's decision-level signals for detecting wrong (non-tool) decisions; n = wrong decisions."""
    dec = json.load(open(repro / "uq_separation_decision.json"))
    rows = []
    for key, lab, _ in SIGNALS[:2]:
        cells = [lab]
        for bench, _ in BENCHES:
            for m, _, _, _ in MODELS:
                u = dec[m][bench][key]
                cells.append("--" if u["auroc"] is None else f"{u['auroc']:.2f}".replace("0.", ".", 1))
        rows.append(" & ".join(cells) + r" \\")
    body = "\n".join(rows)
    (out / "decision_auroc.tex").write_text(rf"""\begin{{tabular}}{{@{{}}l|cc|cc@{{}}}}
\hline
 & \multicolumn{{2}}{{c|}}{{ALFWorld}} & \multicolumn{{2}}{{c}}{{EAI}} \\
Signal & B & T & B & T \\
\hline
{body}
\hline
\end{{tabular}}
""")


def tex(x: str) -> str:
    return x.replace("_", r"\_")


def table_alfworld_games(out: Path, root: Path):
    """Appendix: the 60 ALFWorld valid_unseen games, by task type and game (object--receptacle--room)."""
    games = {}
    for line in open(next((root / "evals" / MODELS[1][0]).glob("alfworld_*_episodes.jsonl"))):
        tid = json.loads(line)["task_id"]  # valid_unseen/<task>-<object>-None-<receptacle>-<room>/trial_<id>
        folder, trial = tid.split("/")[1:3]
        task, obj, _, recep, room = folder.split("-")
        games.setdefault((task, f"{obj}--{recep}--{room}"), []).append(trial.removeprefix("trial_"))
    rows, prev = [], None
    for (task, game), trials in sorted(games.items()):
        rows.append(" & ".join([rf"\texttt{{{tex(task)}}}" if task != prev else "", game,
                                rf"\texttt{{{tex(', '.join(sorted(trials)))}}}"]) + r" \\")
        prev = task
    body = "\n".join(rows)
    (out / "alfworld_games.tex").write_text(rf"""\begin{{tabular}}{{@{{}}lll@{{}}}}
\hline
Task type & Game & Trial IDs \\
\hline
{body}
\hline
\end{{tabular}}
""")


def table_eai_tasks(out: Path, root: Path, rows_n: int = 20):
    """Appendix: the 200 EAI tasks, sorted, column-major; dagger = not scored by EAI's evaluator."""
    d = root / "evals" / MODELS[1][0]
    ids = [json.loads(line)["identifier"] for f in d.glob("eai_*_decisions.jsonl") for line in open(f)]
    scored = set()
    for f in d.glob("eai_eval/**/error_info.json"):
        scored |= set(json.load(open(f)))
    ids = sorted(ids, key=lambda i: tuple(map(int, i.split("_"))))
    cell = [tex(i) + ("" if i in scored else r"$^\dagger$") for i in ids]
    cols = -(-len(cell) // rows_n)
    rows = [" & ".join(cell[c * rows_n + r] for c in range(cols) if c * rows_n + r < len(cell)) + r" \\"
            for r in range(rows_n)]
    body = "\n".join(rows)
    (out / "eai_tasks.tex").write_text(rf"""\begin{{tabular}}{{@{{}}{"l" * cols}@{{}}}}
\hline
{body}
\hline
\end{{tabular}}
""")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT / "data")
    ap.add_argument("--reproduced", type=Path, default=ROOT / "reproduced")
    ap.add_argument("--preview", type=Path, help="also write PNG previews to this directory")
    args = ap.parse_args()
    global PREVIEW
    PREVIEW = args.preview
    root, repro = args.data, args.reproduced
    img, tab = repro / "images", repro / "tables"
    img.mkdir(parents=True, exist_ok=True)
    tab.mkdir(parents=True, exist_ok=True)
    sep = json.load(open(repro / "uq_separation_action.json"))
    fig_auroc(img, sep)
    table_main(tab, root, repro, sep)
    table_signals(tab, repro, sep)
    table_decision_auroc(tab, repro)
    table_alfworld_games(tab, root)
    table_eai_tasks(tab, root)
    print("  wrote", ", ".join(str(p.relative_to(repro)) for p in sorted([*img.iterdir(), *tab.glob("*.tex")])))


if __name__ == "__main__":
    main()
