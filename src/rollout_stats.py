#!/usr/bin/env python3
"""Rollout and judge-call statistics for the 1-GPU speed levers (handoff Phase 0.2).

    python src/rollout_stats.py --tokenizer models/Qwen3-4B-Instruct-2507 \
        --rollouts outputs/trust/rollout_results/v3_agent_uq/<EXP>/train/*.jsonl \
        --judge-log outputs/runs/<job>-1gpu-R0/judge_calls.jsonl \
        [--skip-steps 1] [--json out.json]

Rollout files are verl's `<step>.jsonl` dumps (trainer.rollout_data_dir). If they carry the patched
`response_len` / `response_cap` / `uid` fields those are used; otherwise response length is estimated by
re-tokenizing `output` (special tokens and padding are already stripped there) and groups fall back to `input`.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

THINK_RE = re.compile(r"<think>(.*?)(?:</think>|$)", re.S)
# With <|im_start|> stripped, each later assistant turn starts on a line that is just "assistant".
ASSISTANT_HEADER_RE = re.compile(r"(?m)^assistant$")


def pct(values, qs=(50, 95, 99)):
    if not values:
        return {f"p{q}": None for q in qs} | {"max": None, "n": 0}
    arr = np.asarray(values, dtype=float)
    out = {f"p{q}": float(np.percentile(arr, q)) for q in qs}
    out.update(mean=float(arr.mean()), max=float(arr.max()), n=int(arr.size))
    return out


def step_of(path: Path) -> int:
    try:
        return int(path.stem)
    except ValueError:
        return -1


def load_rollouts(paths: list[Path], skip_steps: int) -> list[dict]:
    rows = []
    for p in sorted(paths, key=step_of):
        if 0 <= step_of(p) <= skip_steps:
            continue
        with open(p) as f:
            rows.extend(json.loads(line) for line in f if line.strip())
    return rows


def rollout_stats(rows: list[dict], tokenizer, cap_override: int | None) -> dict:
    resp_tokens, think_tokens, tool_calls, turns, at_cap = [], [], [], [], 0
    exact = all("response_len" in r for r in rows)
    for r in rows:
        out = r.get("output") or ""
        if exact:
            n = int(r["response_len"])
        else:
            n = len(tokenizer(out, add_special_tokens=False)["input_ids"])
        resp_tokens.append(n)
        cap = cap_override or r.get("response_cap")
        # Exact length can equal the cap; the re-tokenized estimate is short by stripped specials.
        if cap and n >= (cap if exact else 0.98 * cap):
            at_cap += 1
        think = "".join(THINK_RE.findall(out))
        think_tokens.append(len(tokenizer(think, add_special_tokens=False)["input_ids"]) if think else 0)
        tool_calls.append(out.count("<tool_call>"))
        turns.append(int(r["num_turns"]) if "num_turns" in r else 1 + len(ASSISTANT_HEADER_RE.findall(out)))

    groups = defaultdict(list)
    for r in rows:
        groups[r.get("uid") or r.get("input")].append(float(r.get("score", 0.0)))
    multi = {k: v for k, v in groups.items() if len(v) > 1}
    same = sum(1 for v in multi.values() if max(v) - min(v) < 1e-9)
    return {
        "n_trajectories": len(rows),
        "length_source": "response_len (exact)" if exact else "re-tokenized output (estimate)",
        "response_tokens": pct(resp_tokens),
        "share_at_cap": at_cap / len(rows) if rows else None,
        "tool_calls_per_traj": pct(tool_calls),
        "turns_per_traj": pct(turns),
        "turns_source": "agent-loop num_turns" if all("num_turns" in r for r in rows) else "assistant headers (estimate)",
        "think_tokens_per_traj": pct(think_tokens),
        "groups": len(multi),
        "group_size": pct([len(v) for v in multi.values()]),
        "share_groups_all_identical_reward": same / len(multi) if multi else None,
    }


def judge_stats(path: Path) -> dict:
    by_kind = defaultdict(list)
    with open(path) as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                by_kind[rec.get("kind")].append(rec)
    out = {}
    for kind, recs in sorted(by_kind.items()):
        answered = [r for r in recs if r.get("completion_tokens") is not None]
        parsed = [r for r in recs if r.get("json_ok") is not None]
        finish = Counter(r.get("finish_reason") for r in answered)
        out[kind] = {
            "calls": len(recs),
            "no_response (network/HTTP error)": len(recs) - len(answered),
            "completion_tokens": pct([r["completion_tokens"] for r in answered]),
            "finish_length_rate": finish.get("length", 0) / len(answered) if answered else None,
            "json_fail_rate": sum(not r["json_ok"] for r in parsed) / len(parsed) if parsed else None,
            "suggested_cap (p99 -> next 128)": (
                int(np.ceil(np.percentile([r["completion_tokens"] for r in answered], 99) / 128) * 128)
                if answered else None
            ),
        }
        if kind == "tool":
            out[kind]["per_tool_calls"] = dict(Counter(r.get("tool") for r in recs).most_common(10))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rollouts", nargs="*", default=[], help="<step>.jsonl files (globs expanded by the shell)")
    ap.add_argument("--judge-log", nargs="*", default=[], help="JUDGE_CALL_LOG file(s)")
    ap.add_argument("--tokenizer", default="models/Qwen3-4B-Instruct-2507")
    ap.add_argument("--skip-steps", type=int, default=1, help="drop steps <= this (warm-up); 0 keeps all")
    ap.add_argument("--cap", type=int, default=None, help="response cap if the dump lacks response_cap")
    ap.add_argument("--json", help="also write the report here")
    args = ap.parse_args()

    report = {}
    if args.rollouts:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(args.tokenizer)
        rows = load_rollouts([Path(p) for p in args.rollouts], args.skip_steps)
        report["rollouts"] = rollout_stats(rows, tok, args.cap)
    for p in args.judge_log:
        report.setdefault("judge", {})[p] = judge_stats(Path(p))
    if not report:
        ap.error("give --rollouts and/or --judge-log")
    text = json.dumps(report, indent=2)
    print(text)
    if args.json:
        Path(args.json).write_text(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
