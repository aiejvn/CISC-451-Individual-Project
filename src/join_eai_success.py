"""Fill per-task EAI VirtualHome results into an eval dir's EAI episodes file.

eai-eval (action_sequencing, evaluate_results) writes only aggregate numbers to summary.json; per task it
writes executability to error_info.json and goal success to its log. This parses both and writes them
into `eai_<model>_episodes.jsonl` (made by smoke_trust_embodied.py), one record per task.

  python src/join_eai_success.py outputs/eval/<name>
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

TASK = re.compile(r"Task is (.*), file_id is (\S+)")
SUCCESS = re.compile(r"Goals all satisfied: all_pred_success=(True|False)")
PRED = re.compile(r"Predicted: node_match_num=(\d+), edge_match_num=(\d+), action_match_num=(\d+)")
GOLD = re.compile(r"Gold: len\(gold_node_goals\)=(\d+), len\(gold_edge_goals\)=(\d+), len\(gold_action_goals\)=(\d+)")


def parse_log(path: Path) -> dict[str, dict]:
    out, cur = {}, None
    for line in open(path, errors="replace"):
        if m := TASK.search(line):
            cur = out.setdefault(m.group(2), {"task_name": m.group(1)})
        elif cur is None:
            continue
        elif m := SUCCESS.search(line):
            cur["success"] = m.group(1) == "True"
        elif m := PRED.search(line):
            cur["pred_match"] = dict(zip(("node", "edge", "action"), map(int, m.groups())))
        elif m := GOLD.search(line):
            cur["gold_goals"] = dict(zip(("node", "edge", "action"), map(int, m.groups())))
    return out


def main(run_dir: Path) -> None:
    logs = sorted(run_dir.glob("logs/action_sequencing_eval_*.log"))
    if not logs:
        sys.exit(f"no eai-eval log under {run_dir}/logs")
    per_task = parse_log(logs[-1])
    errors = {}
    for f in run_dir.glob("eai_eval/**/error_info.json"):
        errors.update(json.load(open(f)))
    for ep_file in run_dir.glob("eai_*_episodes.jsonl"):
        recs = [json.loads(line) for line in open(ep_file)]
        for r in recs:
            t = per_task.get(r["task_id"], {})
            e = errors.get(r["task_id"], {})
            r.update(success=t.get("success"), task_name=t.get("task_name"), pred_match=t.get("pred_match"),
                     gold_goals=t.get("gold_goals"), executable=e.get("executable"),
                     error_type=e.get("error_type"), error_action=e.get("error_action"))
        with open(ep_file, "w") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")
        n = sum(r["success"] is not None for r in recs)
        print(f"{ep_file}: {n}/{len(recs)} tasks scored, {sum(bool(r['success']) for r in recs)} successful")


if __name__ == "__main__":
    for d in sys.argv[1:]:
        main(Path(d))
