"""paper_numbers.py: the evaluation results quoted in the report's text, recomputed from the data.

    python3 src/paper_numbers.py [--data data] [--reproduced reproduced]

Normally run by src/reproduce.py, which writes the list to reproduced/paper_numbers.txt; reads that script's other
outputs. Grouped by report section. The generated tables and the figure are written by make_figures.py and are not
repeated here. Standard library only; the balanced-set row counts also need pyarrow (skipped without it).

Not computed from data/: the ALFWorld and EAI rows of Table tab:data (from the public benchmarks) and the step count and
GPU-hours of Appendix tab:train (from training logs, not shipped).
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import re
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import analyze_uq_separation as A  # noqa: E402

B, T = "base-outcome-only", "final-TRUST"  # baseline (base policy, step 0) and TRUST + GRPO (step 563)
BENCHES = ("alfworld", "eai")
SIGNALS = ("uq_option", "uq_chosen", "ans_nll_mean", "ans_ent_mean", "ans_ent_max",
           "se_entropy", "sample_disagree", "letter_entropy", "uq_verbal")
TOKEN = ("ans_ent_mean", "ans_nll_mean")
SAMPLING = ("se_entropy", "sample_disagree")


def pct(x, d=1):
    return f"{100 * x:.{d}f}\\%"


def f2(x):
    return f"{x:.2f}"


class Data:
    def __init__(self, data: Path, repro: Path):
        self.root = data
        self.evals = data / "evals"
        self.sep = json.load(open(repro / "uq_separation_action.json"))
        self.dec = json.load(open(repro / "uq_separation_decision.json"))
        self.detail = {(r["model"], r["bench"], r["signal"]): r
                       for r in csv.DictReader(open(repro / "separation_detail.csv"))}
        self.tasks = {(r["model"], r["bench"]): r for r in csv.DictReader(open(repro / "task_results.csv"))}

    def executable(self, m):
        return A.eai_executable(self.evals / m)

    def recs(self, m, bench, scored=True):
        out = [json.loads(line) for f in (self.evals / m).glob(f"{bench}_*_decisions.jsonl") for line in open(f)]
        if bench == "eai" and scored:
            ex = self.executable(m)
            out = [r for r in out if r["identifier"] in ex]
        return out

    def episodes(self, m):
        return [json.loads(line) for f in (self.evals / m).glob("alfworld_*_episodes.jsonl") for line in open(f)]

    def eai_errors(self, m):
        f = next((self.evals / m).glob("eai_eval/**/error_info.json"))
        return [v.get("error_type") for v in json.load(open(f)).values()]


def results(D: Data):
    """Yield (report section, description, value)."""
    sep, det = D.sep, D.detail

    def auc(m, b, k):
        return sep[m][b][k]["auroc"]

    def pc(x):
        return f"{100 * x:.1f}%"

    def r2(x):
        return f"{x:.2f}"

    # --- Dataset: CM2 training data (Table tab:data)
    S = "Dataset: CM2 training data (tab:data)"
    conv = [json.loads(line) for line in open(D.root / "training/cm2_labeled_keyturns.jsonl")]
    kt = [t for c in conv for t in c["key_turns"]]
    ck = [c["n_checklist"] for c in conv]
    yield S, "labeled CM2 conversations", f"{len(conv):,}"
    yield S, "checklist items per prompt, mean / range", f"{st.mean(ck):.1f} / {min(ck)}-{max(ck)}"
    yield S, "labeled key turns (per conversation)", f"{len(kt):,} ({len(kt) / len(conv):.1f})"
    names = {"A": "DIRECT", "B": "TOOL", "C": "ASK", "D": "UNABLE"}
    yield S, "key-turn labels", ", ".join(f"{names[a]} {sum(t['gt_action'] == a for t in kt)}" for a in "ABCD")
    yield S, "'high' uncertainty targets", str(sum(t["uq_target_type"] == "high" for t in kt))
    if importlib.util.find_spec("pyarrow"):
        import pyarrow.parquet as pq
        n = {k: pq.ParquetFile(D.root / f"training/cm2_aug_only_balanced_{k}.parquet").metadata.num_rows
             for k in ("train", "train_split_val", "val")}
        yield S, "balanced training / held-out / validation conversations", f"{n['train']:,} / {n['train_split_val']} / {n['val']}"

    # --- Training configuration (Appendix tab:train)
    S = "Training configuration (tab:train)"
    cfg = (D.root / "training/job_config.yaml").read_text()

    def c(k):
        return re.search(rf"^\s*{k}: '?([^'\n]+)'?$", cfg, re.M).group(1)
    yield S, "policy / judge", f"{c('MODEL_PATH').rsplit('/', 1)[-1]} / {c('JUDGE_MODEL_NAME')}"
    yield S, "prompts per step x rollouts", f"{c('TRAIN_BATCH_SIZE')} x {c('ROLLOUT_N')}"
    yield S, "learning rate / KL coefficient", f"{c('LR')} / {c('KL_LOSS_COEF')}"
    yield S, "max prompt / response tokens", f"{c('MAX_PROMPT_LENGTH')} / {c('MAX_RESPONSE_LENGTH')}"
    yield S, "judge verdict cap (tokens) / epochs / GPUs", f"{c('CHECK_MAX_TOKENS')} / {c('TOTAL_EPOCHS')} / {c('NUM_GPUS_PER_NODE')}"

    # --- Embodied evaluation protocol
    S = "Embodied evaluation protocol"
    yield S, "ALFWorld valid_unseen games sampled (of 134)", str(len(D.episodes(T)))
    n_all, n_scored = len(D.recs(T, "eai", scored=False)), len(D.executable(T))
    yield S, "EAI action-sequencing tasks sampled", str(n_all)
    yield S, "EAI tasks not scored by the evaluator / scored", f"{n_all - n_scored} / {n_scored}"
    yield S, "EAI tasks not scored (marked in the appendix)", ", ".join(unscored_tasks(D) or ["differs by agent"])

    # --- RQ1: ALFWorld
    S = "RQ1 results: ALFWorld"
    vb, vt = D.tasks[(B, "alfworld")], D.tasks[(T, "alfworld")]
    yield S, "valid (admissible) actions, baseline -> TRUST", f"{vb['valid_action_pct']}% -> {vt['valid_action_pct']}%"

    def ep(m):
        e = D.episodes(m)
        return dict(n=len(e), won=sum(bool(x["success"]) for x in e),
                    steps=st.mean(len(x["transcript"]) for x in e),
                    malformed=sum(not x["success"] and len(x["transcript"]) < 15 and not x["transcript"][-1].get("command")
                                  for x in e))
    eb, et = ep(B), ep(T)
    yield S, "mean decisions per episode, TRUST vs. baseline", f"{et['steps']:.1f} vs. {eb['steps']:.1f}"
    yield S, "baseline episodes ending on a malformed tool call", f"{eb['malformed']}/{eb['n']}"
    yield S, "games won, baseline / TRUST", f"{eb['won']}/{eb['n']} / {et['won']}/{et['n']}"

    # --- RQ1: EAI
    S = "RQ1 results: EAI"
    tb, tt = D.tasks[(B, "eai")], D.tasks[(T, "eai")]

    def rate(r, k):
        return int(r[k]) / int(r["eai_scored"])
    yield S, "executable plans, baseline -> TRUST", f"{pc(rate(tb, 'eai_executable'))} -> {pc(rate(tt, 'eai_executable'))}"
    yield S, "goal success, baseline -> TRUST", f"{pc(rate(tb, 'eai_success'))} -> {pc(rate(tt, 'eai_success'))}"
    errb, errt = D.eai_errors(B), D.eai_errors(T)

    def top(errs):
        e = max({x for x in errs if x}, key=errs.count)
        return f"{e} ({errs.count(e)})"
    yield S, "most common EAI error, baseline / TRUST", f"{top(errb)} / {top(errt)}"
    yield S, "EAI parsing errors, baseline / TRUST", f"{errb.count('parsing error')} / {errt.count('parsing error')}"

    # --- RQ1: decision accuracy
    S = "RQ1 results: decision accuracy (share of tool calls)"
    for m, name in ((T, "TRUST"), (B, "baseline")):
        a = [sum(r.get("decision") == "B" for r in D.recs(m, b)) / len(D.recs(m, b)) for b in BENCHES]
        yield S, f"{name}, ALFWorld / EAI", f"{pc(a[0])} / {pc(a[1])}"
    wrong = [r for r in D.recs(T, "alfworld") if r.get("decision") != "B"]
    yield S, "TRUST ALFWorld non-tool decisions that ask for information (C)", \
        f"{sum(r.get('decision') == 'C' for r in wrong)} of {len(wrong)}"
    yield S, "TRUST EAI non-tool decisions", str(sum(r.get("decision") != "B" for r in D.recs(T, "eai")))

    # --- RQ1: analysis
    S = "RQ1 results: TRUST's uncertainty (UQ_opt)"
    yield S, "AUROC for wrong decisions, TRUST, ALFWorld", r2(D.dec[T]["alfworld"]["uq_option"]["auroc"])
    for m, name in ((T, "TRUST"), (B, "baseline")):
        yield S, f"AUROC for invalid actions, {name}, ALFWorld / EAI", \
            f"{r2(auc(m, 'alfworld', 'uq_option'))} / {r2(auc(m, 'eai', 'uq_option'))}"
    yield S, "AUROC for invalid actions of UQ_ch, TRUST, ALFWorld / EAI", \
        f"{r2(auc(T, 'alfworld', 'uq_chosen'))} / {r2(auc(T, 'eai', 'uq_chosen'))}"

    # --- RQ2: best signal
    S = "RQ2 results: uncertainty signals (AUROC for invalid actions)"
    yield S, "TRUST, Ent-mean and NLL, ALFWorld", f"{r2(auc(T, 'alfworld', 'ans_ent_mean'))} and {r2(auc(T, 'alfworld', 'ans_nll_mean'))}"
    yield S, "TRUST, Ent-mean and NLL, EAI", f"{r2(auc(T, 'eai', 'ans_ent_mean'))} and {r2(auc(T, 'eai', 'ans_nll_mean'))}"

    def k50(b, k):
        return float(det[(T, b, k)]["valid_keep50"])
    for b in BENCHES:
        best_a = max(SIGNALS, key=lambda k, b=b: auc(T, b, k))
        best_k = max(SIGNALS, key=lambda k, b=b: k50(b, k))
        yield S, f"TRUST, best AUROC / best K50, {b}", \
            f"{best_a} ({r2(auc(T, b, best_a))}) / {best_k} ({100 * k50(b, best_k):.0f}%)"
    both = [k for k in SIGNALS if all(sep[B][b][k]["auroc_ci95"][0] > 0.5 for b in BENCHES)]
    yield S, "baseline signals above chance (CI > 0.5) on both benchmarks", ", ".join(both) or "none"

    # --- RQ2: sampling-based
    yield S, "semantic entropy / disagreement, both agents, EAI", \
        f"{r2(min(auc(m, 'eai', k) for m in (B, T) for k in SAMPLING))} - {r2(max(auc(m, 'eai', k) for m in (B, T) for k in SAMPLING))}"
    yield S, "semantic entropy / disagreement, both agents, ALFWorld", \
        f"{r2(min(auc(m, 'alfworld', k) for m in (B, T) for k in SAMPLING))} - {r2(max(auc(m, 'alfworld', k) for m in (B, T) for k in SAMPLING))}"
    cost = {k: st.mean(sep[m][b][k]["extra_s_per_decision"] for m in (B, T) for b in BENCHES) for k in SIGNALS}
    # sampling signals share one sampling pass; count each distinct non-sampling cost once
    others = sum({cost[k] for k in SIGNALS if k not in SAMPLING + ("letter_entropy",)})
    yield S, "extra seconds per decision, sampling vs. all other signals combined", f"{cost['se_entropy']:.1f} vs. {others:.1f}"

    # --- RQ2: verbalized
    best_b = max(SIGNALS, key=lambda k: auc(B, "alfworld", k))
    yield S, "baseline, best signal on ALFWorld", f"{best_b} ({r2(auc(B, 'alfworld', best_b))})"
    yield S, "verbal, TRUST, ALFWorld", r2(auc(T, "alfworld", "uq_verbal"))
    yield S, "verbal, baseline / TRUST, EAI", f"{r2(auc(B, 'eai', 'uq_verbal'))} / {r2(auc(T, 'eai', 'uq_verbal'))}"

    # --- Discussion: threats to validity
    S = "Discussion: threats to validity"
    for m, name in ((T, "TRUST"), (B, "baseline")):
        recs = D.recs(m, "alfworld")
        yield S, f"ALFWorld decisions with a forced tool call, {name}", f"{sum(r.get('decision') != 'B' for r in recs)} of {len(recs)}"
    for b in BENCHES:
        lo, hi = sep[T][b]["ans_ent_mean"]["auroc_ci95"]
        yield S, f"Ent-mean AUROC 95% CI, TRUST, {b}", f"[{r2(lo)}, {r2(hi)}]"


def unscored_tasks(D: Data):
    """EAI tasks the evaluator did not score, if identical for both agents."""
    sets = [{r["identifier"] for r in D.recs(m, "eai", scored=False)} - set(D.executable(m)) for m in (B, T)]
    return sorted(sets[0], key=lambda i: tuple(map(int, i.split("_")))) if sets[0] == sets[1] else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=ROOT / "data")
    ap.add_argument("--reproduced", type=Path, default=ROOT / "reproduced")
    args = ap.parse_args()
    section = None
    for sec, what, value in results(Data(args.data, args.reproduced)):
        if sec != section:
            print(f"{'' if section is None else chr(10)}== {sec}")
            section = sec
        print(f"  {what}: {value}")


if __name__ == "__main__":
    main()
