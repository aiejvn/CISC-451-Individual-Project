"""Basic characteristics of the datasets used in the report (read-only; writes nothing).

  .venv-trust/bin/python src/data_stats.py

ALFWorld   valid_unseen (the eval_out_of_distribution split our harness samples from)
EAI        VirtualHome action-sequencing tasks + the generated prompts the harness uses
CM2        TRUST's RL training conversations, the labeler's key-turn A/B/C/D labels,
           and the balanced training set
"""
from __future__ import annotations

import ast
import json
import statistics as st
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
V3 = ROOT / "outputs/trust/data/v3"


def summ(xs):
    xs = list(xs)
    return f"n={len(xs)} mean={st.mean(xs):.1f} median={st.median(xs):.0f} min={min(xs)} max={max(xs)}"


def loads(x):
    return json.loads(x) if isinstance(x, str) else x


def alfworld():
    print("== ALFWorld (valid_unseen)")
    split = ROOT / "data/alfworld/json_2.1.1/valid_unseen"
    games = sorted(split.glob("*/*/game.tw-pddl"))
    tasks = [g.parent.parent.name for g in games]
    print("task directories:", len(set(tasks)), " playable games (trials):", len(games))
    print("games per task type:", dict(Counter(t.split("-")[0] for t in tasks)))
    print("scenes (floorplans):", len({t.split("-")[-1] for t in tasks}))
    steps = []
    for g in games:
        traj = json.load(open(g.parent / "traj_data.json"))
        steps.append(len(traj["plan"]["high_pddl"]))
    print("expert high-level plan length:", summ(steps))


def eai():
    print("\n== EAI VirtualHome")
    v = pd.read_parquet(ROOT / "data/eai/data/virtualhome-00000-of-00001.parquet")
    print("tasks:", len(v), " scenes:", v.scene_id.nunique(), " task categories:", v.task_name.nunique())
    print("top categories:", dict(Counter(v.task_name).most_common(8)))
    traj = v.action_trajectory.map(lambda s: len(ast.literal_eval(s)))
    print("gold action-trajectory length:", summ(traj))
    goals = v.original_goal.map(lambda s: ast.literal_eval(s))
    print("state/relation goals per task:", summ(goals.map(lambda g: len(g["goal"]))))
    print("tasks with action goals:", int(goals.map(lambda g: bool(g["actions"])).sum()))
    p = json.load(open(ROOT / "outputs/eval/cold-start-v2/eai/virtualhome/generate_prompts/action_sequencing/helm_prompt.json"))
    print("generated action-sequencing prompts:", len(p), " prompt chars:", summ(len(x["llm_prompt"]) for x in p))


def cm2():
    print("\n== CM2 (TRUST RL data)")
    raw = pd.read_parquet(ROOT / "data/cm2/rl/checklist_annotated_rl_selected_by_stats_forverl_train.parquet")
    val = pd.read_parquet(ROOT / "data/cm2/rl/checklist_annotated_rl_selected_by_stats_forverl_val.parquet")
    print("raw conversations: train", len(raw), " val", len(val))
    msgs = raw.messages.map(loads)
    print("messages per conversation:", summ(msgs.map(len)))
    print("roles:", dict(Counter(m["role"] for ms in msgs for m in ms)))
    print("checklist items per conversation:",
          summ(raw.checklists.map(lambda c: sum(len(t) for t in loads(c)) if loads(c) is not None else 0)))

    aug = pd.read_parquet(V3 / "build-cm2-aug-balanced/cm2_augmented/cm2_when2call_augmented.parquet")
    ann = aug.extra_info.map(lambda e: loads(e).get("when2call_annotations") or [])
    labels = Counter(a.get("gt_action") for anns in ann for a in anns)
    print("\nlabeled conversations:", len(aug), " with >=1 key turn:", int((ann.map(len) > 0).sum()))
    print("key turns per conversation:", summ(ann.map(len)))
    print("key-turn labels (A direct, B tool, C ask, D cannot):", dict(sorted(labels.items(), key=str)))
    print("uq target types:", dict(Counter(a.get("uq_target_type") for anns in ann for a in anns)))

    bal = pd.read_parquet(V3 / "train-cm2-aug-balanced-no-neg/mixed/cm2_aug_only_balanced_train.parquet")
    bann = bal.extra_info.map(lambda e: loads(e).get("when2call_annotations") or [])
    print("\nbalanced TRUST train set:", len(bal), "conversations;",
          "labels:", dict(sorted(Counter(a.get("gt_action") for anns in bann for a in anns).items(), key=str)))


def tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(ROOT / "outputs/trust/hf/trust-step50")


def ntok(tok, text):
    return len(tok(text, add_special_tokens=False)["input_ids"])


def extra():
    """More basic statistics: lengths in Qwen3 tokens, tools, objects, cross-tabs."""
    tok = tokenizer()

    print("\n== ALFWorld extra")
    split = ROOT / "data/alfworld/json_2.1.1/valid_unseen"
    trajs = [json.load(open(g.parent / "traj_data.json")) for g in sorted(split.glob("*/*/game.tw-pddl"))]
    descs = [a["task_desc"] for t in trajs for a in t["turk_annotations"]["anns"]]
    print("goal description tokens:", summ(ntok(tok, d) for d in descs))
    print("objects placed per scene:", summ(len(t["scene"]["object_poses"]) for t in trajs))
    print("low-level expert actions:", summ(len(t["plan"]["low_actions"]) for t in trajs))

    print("\n== EAI extra")
    v = pd.read_parquet(ROOT / "data/eai/data/virtualhome-00000-of-00001.parquet")
    def objs(pddl):
        body = pddl.split("(:objects", 1)[1].split(")", 1)[0]
        return sum(len(line.split(" - ")[0].split()) for line in body.strip().splitlines() if " - " in line)
    def init(pddl):
        body = pddl.split("(:init", 1)[1].split("(:goal", 1)[0]
        return body.count("(")
    print("objects per task (PDDL):", summ(v.transition_model.map(objs)))
    print("initial-state facts per task:", summ(v.transition_model.map(init)))
    acts = Counter(a.split("]")[0].strip("[") for s in v.action_trajectory for a in ast.literal_eval(s))
    print("distinct action types in gold plans:", len(acts), " top:", dict(acts.most_common(6)))
    print("description tokens:", summ(v.natural_language_description.map(lambda d: ntok(tok, d))))
    p = json.load(open(ROOT / "outputs/eval/cold-start-v2/eai/virtualhome/generate_prompts/action_sequencing/helm_prompt.json"))
    print("action-sequencing prompt tokens:", summ(ntok(tok, x["llm_prompt"]) for x in p))

    print("\n== CM2 extra")
    raw = pd.read_parquet(ROOT / "data/cm2/rl/checklist_annotated_rl_selected_by_stats_forverl_train.parquet")
    tools = raw.extra_info.map(lambda e: loads(e["tools"]) if isinstance(e["tools"], str) else list(e["tools"]))
    print("tools offered per prompt:", summ(tools.map(len)))
    print("distinct tool names:", len({t["function"]["name"] for ts in tools for t in ts}))
    user = raw.messages.map(lambda ms: loads(ms)[0]["content"])
    print("user request tokens:", summ(user.map(lambda u: ntok(tok, u))))
    print("tool-schema tokens per prompt:", summ(tools.map(lambda ts: ntok(tok, json.dumps(ts)))))
    def items(x):
        if isinstance(x, dict):
            yield x
        elif x is not None:
            for y in x:
                yield from items(y)
    ev = Counter(e.get("from") for c in raw.checklists for it in items(c) for e in it.get("evidence", []))
    print("checklist evidence sources:", dict(ev))

    aug = pd.read_parquet(V3 / "build-cm2-aug-balanced/cm2_augmented/cm2_when2call_augmented.parquet")
    ann = [a for e in aug.extra_info for a in (loads(e).get("when2call_annotations") or [])]
    xt = pd.crosstab(pd.Series([a.get("gt_action") for a in ann], name="label"),
                     pd.Series([a.get("uq_target_type") for a in ann], name="uq target"))
    print("label x uncertainty target:\n" + xt.to_string())
    print("key-turn position (turn_idx):", dict(Counter(a["turn_idx"] for a in ann)))
    for lab in "ACD":
        print(lab, "reason types:", dict(Counter(a["reason_type"] for a in ann if a["gt_action"] == lab).most_common(4)))


if __name__ == "__main__":
    alfworld()
    eai()
    cm2()
    extra()
