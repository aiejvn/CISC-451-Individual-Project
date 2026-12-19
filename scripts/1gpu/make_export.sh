#!/bin/bash
# Build /export (= /workspace/cisc451/export, persistent; /export is a symlink) with code, weights,
# training metrics + rollouts, and eval numbers (round 1 mid-training, round 2 final). Idempotent:
# rerun to pick up new results (rsync --size-only skips files already copied). NO_WEIGHTS=1 skips weights.
set -euo pipefail
ROOT=/root/CISC-451-Individual-Project; cd "$ROOT"
E=/workspace/cisc451/export
# geesefs refuses chmod, so rsync exits 23 with "failed to set permissions" even though every file copied;
# accept exactly that, fail on anything else.
RS() {
  local err; err=$(mktemp)
  rsync -r --size-only --no-perms --no-owner --no-group --inplace "$@" 2> "$err" && { rm -f "$err"; return 0; }
  local rc=$?
  if [ $rc = 23 ] && ! grep -v -e 'failed to set permissions' -e 'some files/attrs were not transferred' "$err" | grep -q .; then
    rm -f "$err"; return 0; fi
  cat "$err" >&2; rm -f "$err"; return $rc
}
log() { echo "[$(date '+%F %T')] export: $*"; }
mkdir -p "$E"/{code,weights,training,evals}

# --- code: source tree (no venvs, no data/model links), modified TRUST tree, git history + uncommitted diff
RS --exclude='__pycache__' --exclude='*.pyc' \
  src scripts resume configs docs patches slurm report README.md LICENSE .gitignore .gitmodules "$E/code/"
mkdir -p "$E/code/external"
RS --exclude='.git' --exclude='__pycache__' --exclude='*.pyc' external/TRUST "$E/code/external/"
RS --exclude='data' rorqual-migration "$E/code/" 2>/dev/null || true
cp outputs/runs/launch/*.sh outputs/eval/round2_launch.sh "$E/code/" 2>/dev/null || true
git bundle create "$E/code/repo.bundle" --all 2>/dev/null
{ git rev-parse HEAD; git status --short; } > "$E/code/GIT_STATE.txt"
git diff > "$E/code/uncommitted.diff"
git -C external/TRUST diff > "$E/code/trust_uncommitted.diff"
log "code done"

# --- weights (HF format): mid-training eval (200), pre-hacking (375), final (563)
if [ "${NO_WEIGHTS:-0}" != 1 ]; then
  for s in 200 375 563; do
    src=outputs/trust/hf/main-step$s
    [ -f "$src/config.json" ] || { log "weights step $s missing, skipped"; continue; }
    RS "$src" "$E/weights/"; log "weights step $s done"
  done
fi

# --- training: per-step metrics, configs, judge call logs, rollouts with judge scores, tensorboard
for r in local231755-1gpu-main:steps001-200 local677487-1gpu-main-r200b:steps201-563; do
  d=${r%%:*}; tag=${r##*:}; mkdir -p "$E/training/$tag"
  RS outputs/runs/$d/{metrics.jsonl,job_config.yaml,judge_calls.jsonl,cpu.csv,gpu_mem.csv} "$E/training/$tag/"
done
cp outputs/runs/LAUNCH_COMMANDS.md "$E/training/"
RS outputs/trust/rollout_results/v3_agent_uq/1gpu-main-local231755/train/ "$E/training/rollouts/"
RS outputs/trust/tensorboard/1gpu "$E/training/tensorboard/"
python3 - "$E" <<'EOF'
# metrics_every10.csv: one row per 10 steps (reward, entropy, length, cap share, loop share, language drift)
import json, re, csv, sys, statistics as st
E = sys.argv[1]
met = {}
for f, lo in [("steps001-200", 1), ("steps201-563", 201)]:
    for l in open(f"{E}/training/{f}/metrics.jsonl"):
        r = json.loads(l)
        if r["step"] >= lo and (f == "steps201-563" or r["step"] <= 200): met[r["step"]] = r["data"]
def loops(o):
    t = o[-600:]
    for k in range(1, 40):
        u = t[-k:]
        if u.strip() and t.count(u) * k > 0.8 * len(t): return True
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
        for l in open(f"{E}/training/rollouts/{s}.jsonl"):
            o = json.loads(l)["output"]; n += 1; lp += loops(o); dr += drift(o)
    m = lambda k: round(st.mean(met[s][k] for s in S), 4)
    rows.append(dict(steps=f"{S[0]}-{S[-1]}", reward=m("critic/score/mean"), entropy=m("actor/entropy"),
                     response_len=m("response_length/mean"), capped_share=m("response_length/clip_ratio"),
                     loop_share=round(lp / n, 4), drift_share=round(dr / n, 4), kl_loss=m("actor/kl_loss"),
                     step_seconds=m("timing_s/step"), n_outputs=n))
with open(f"{E}/training/metrics_every10.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(f"metrics_every10.csv: {len(rows)} rows, steps 1-{max(met)}")
EOF
log "training done"

# --- evals: round 1 (mid-training, base vs step 200), round 2 (final: base / 375 / 563 + UQ signals)
RS --exclude='eai_responses' outputs/eval/round1 "$E/evals/"
[ -d outputs/eval/round2 ] && RS outputs/eval/round2 "$E/evals/"
python3 - "$E" <<'EOF'
import json, glob, os, sys
E = sys.argv[1]; out = ["# Eval numbers", ""]
for rnd in ["round1", "round2"]:
    fs = sorted(glob.glob(f"{E}/evals/{rnd}/*/*_summary.json"))
    if not fs: out += [f"## {rnd}: not run yet", ""]; continue
    out += [f"## {rnd}", "", "| model | bench | decisions | decision acc | task success | malformed tool calls | invalid cmds |",
            "|---|---|---|---|---|---|---|"]
    for f in fs:
        d = json.load(open(f)); m = f.split("/")[-2]; b = os.path.basename(f).split("_")[0]
        out.append(f"| {m} | {b} | {d.get('n_decisions')} | {d.get('decision_accuracy')} | {d.get('task_success', '')} "
                   f"| {d.get('malformed_tool_calls', '')} | {d.get('invalid_commands', '')} |")
    for t in sorted(glob.glob(f"{E}/evals/{rnd}/uq_separation_*.txt")):
        out += ["", f"### {os.path.basename(t)}", "", "```", open(t).read().rstrip(), "```"]
    out.append("")
open(f"{E}/evals/SUMMARY.md", "w").write("\n".join(out) + "\n")
EOF
log "evals done"

cat > "$E/README.md" <<'EOF'
# CISC-451 export: TRUST v3 on one H200 (Qwen3-4B-Instruct-2507 policy, Qwen3-30B-A3B FP8 judge)

- `code/`: source (`src/`, `scripts/`, `resume/`, `docs/`, `report/`, `patches/`), the modified TRUST tree
  (`external/TRUST`, no .git), launch scripts, `repo.bundle` (full git history: `git clone repo.bundle`),
  `GIT_STATE.txt` + `uncommitted.diff` / `trust_uncommitted.diff` (the work is not committed).
  `patches/trust-speed-levers.patch` holds every change to the TRUST tree.
- `weights/main-step{200,375,563}`: HF checkpoints. 200 = mid-training eval, 375 = last step before the
  "---" padding reward hack (from ~470), 563 = final (1 epoch).
- `training/`: `steps001-200/` and `steps201-563/` (per-step `metrics.jsonl`, `job_config.yaml`,
  `judge_calls.jsonl`, CPU/GPU traces; the second launch resumed from step 200), `metrics_every10.csv`
  (reward, entropy, length, cap/loop/drift shares per 10 steps), `rollouts/<step>.jsonl` (every rollout
  with input, output, judge-based score), `tensorboard/`, `LAUNCH_COMMANDS.md` (exact commands).
- `evals/round1/`: mid-training eval, base vs step 200 (ALFWorld valid_unseen 10 games, EAI VirtualHome).
  `evals/round2/`: final eval, base / step 375 / step 563 (ALFWorld 60 games, EAI 200 tasks, seed 0) with
  UQ signals (`uq_separation_{action,decision}.*`). `evals/SUMMARY.md`: the numbers in one table.
- Not here: base/judge weights (public: Qwen/Qwen3-4B-Instruct-2507, Qwen/Qwen3-30B-A3B-Instruct-2507-FP8),
  training/eval data (`/workspace/cisc451/{data,outputs/trust/data}`, `rorqual-migration/data`), venvs
  (`/workspace/cisc451/backup/<stamp>/venvs.tar`).
EOF
[ -e /export ] || ln -s "$E" /export
du -sh --apparent-size "$E"/* | sed 's/^/  /'
log "done: $E (/export)"
