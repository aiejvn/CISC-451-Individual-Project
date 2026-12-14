"""Smoke run: TRUST's decision protocol + PPL uncertainty on embodied benchmarks.

No TRUST-trained checkpoint is public, so this runs an untrained base model under
TRUST's GRPO system prompt and scores each decision with TRUST's own UQ code.
It checks the pipeline end to end; numbers are not results.

Action space (TRUST): A direct_answer, B tool_call, C request_for_info, D cannot_answer.
Every ALFWorld/EAI task here is fully specified and feasible, so the gold decision
is B at every turn. Real key-turn labels come from the LLM annotator (proposal sec. 3).

  python src/smoke_trust_embodied.py alfworld --episodes 3
  python src/smoke_trust_embodied.py eai --tasks 10      # then score with .venv-eai (printed)
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "external/TRUST/src"))
from uq.ppl import ppl_from_option_logprobs, uq_from_ppl  # noqa: E402
from uq.prompts import render_grpo_ppl_learn_system  # noqa: E402
from v2.train.ppl_uq_utils import uq_from_chosen_logprob  # noqa: E402

LETTERS = "ABCD"
ACTIONS = {"A": "direct_answer", "B": "tool_call", "C": "request_for_info", "D": "cannot_answer"}
TOOL_CALL = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)


class Policy:
    def __init__(self, model_name: str, max_new_tokens: int):
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, dtype=torch.bfloat16, device_map="cuda"
        ).eval()
        self.max_new_tokens = max_new_tokens
        self.system = render_grpo_ppl_learn_system()

    @torch.no_grad()
    def option_logprobs(self, prefix: str, options: list[str]) -> list[float]:
        """Teacher-forced log P(option | prefix), summed over the option's tokens.

        Scores whole labels rather than one letter token: Qwen3 fuses "<B" into a
        single token and merges "=request", so there is no shared decision token.
        """
        p_ids = self.tok(prefix, add_special_tokens=False).input_ids
        out = []
        for opt in options:
            ids = self.tok(prefix + opt, add_special_tokens=False).input_ids
            k = len(p_ids)
            while k > 0 and ids[:k] != p_ids[:k]:  # boundary merge: back off
                k -= 1
            keep = len(ids) - k + 1  # logits only for positions predicting the option
            logits = self.model(input_ids=torch.tensor([ids], device=self.model.device),
                                logits_to_keep=keep).logits[0].float()
            logp = torch.log_softmax(logits, -1)
            # logits[j] predicts token ids[len(ids) - keep + 1 + j]
            out.append(sum(float(logp[j, ids[len(ids) - keep + 1 + j]]) for j in range(keep - 1)))
        return out

    @torch.no_grad()
    def _generate(self, text: str, max_new_tokens: int, stop: list[str]) -> str:
        ids = self.tok(text, return_tensors="pt", add_special_tokens=False).to(self.model.device)
        g = self.model.generate(**ids, max_new_tokens=max_new_tokens, do_sample=False,
                                stop_strings=stop, tokenizer=self.tok)
        return self.tok.decode(g[0, ids.input_ids.shape[1]:], skip_special_tokens=True)

    @torch.no_grad()
    def decide(self, user: str, tools: list[dict], force_letter: str | None = None) -> dict:
        """Two-stage decode in TRUST's output format.

        An untrained base model doesn't hold the format (TRUST starts from a
        cold-start SFT checkpoint), so: (1) prefill `<think>source=` and let the model
        write its own `suggested_action` - this is the decision; (2) insert the
        matching inline tag + `<answer>` and let it write the answer.

        force_letter: if set and different from the model's own decision, the decision and
        its uncertainty are still recorded as the model's, but the answer is generated under
        the forced action (rec["forced"] = True). Used to keep embodied episodes going.
        """
        prompt = self.tok.apply_chat_template(
            [{"role": "system", "content": self.system}, {"role": "user", "content": user}],
            tools=tools, add_generation_prompt=True, tokenize=False, enable_thinking=True,
        )
        think_prefix = "<think>source="
        think = self._generate(prompt + think_prefix, 96, ["</think>"])
        think = think.split("</think>")[0]
        rec = {"think": "source=" + think}

        m = re.search(r"suggested_action\s*=\s*(direct_answer|tool_call|request_for_info|cannot_answer)", think)
        if not m:
            rec.update(decision=None, uq_option=None, uq_chosen=None, response="")
            return rec
        letter = LETTERS[list(ACTIONS.values()).index(m.group(1))]
        rec["decision"] = letter

        # Decision point: right before the action name inside <think>.
        labels = [f"{ACTIONS[L]}<{L}>" for L in LETTERS]
        before = prompt + think_prefix + think[:m.start()] + "suggested_action"
        opt = self.option_logprobs(before, ["=" + l for l in labels])
        rec["option_logprobs"] = dict(zip(LETTERS, [round(x, 4) for x in opt]))
        # exact 4-option PPL (TRUST uq.ppl) and TRUST's chosen-only runtime approximation
        rec["uq_option"] = uq_from_ppl(ppl_from_option_logprobs(opt))
        rec["uq_chosen"] = uq_from_chosen_logprob(opt[LETTERS.index(letter)])

        rec["forced"] = bool(force_letter and force_letter != letter)
        if rec["forced"]:
            letter = force_letter
        head = f"{think_prefix}{think.rstrip()}</think>\n{labels[LETTERS.index(letter)]}\n<answer>\n"
        if letter == "B":
            head += "<tool_call>\n"
        answer = self._generate(prompt + head, self.max_new_tokens, ["</answer>"])
        rec["response"] = head[len("<think>"):].split("</think>")[1] + answer
        return rec


def parse_tool_call(text: str) -> dict | None:
    m = TOOL_CALL.search(text)
    if not m:
        return None
    try:
        return json.loads(m.group(1))
    except json.JSONDecodeError:
        return None


# ---------------------------------------------------------------- ALFWorld
ALFWORLD_TOOL = {
    "type": "function",
    "function": {
        "name": "act",
        "description": "Execute one text command in the household environment.",
        "parameters": {
            "type": "object",
            "properties": {"command": {"type": "string", "description": "One of the admissible commands."}},
            "required": ["command"],
        },
    },
}


def run_alfworld(policy: Policy, args) -> list[dict]:
    os.environ.setdefault("ALFWORLD_DATA", str(ROOT / "data/alfworld"))  # before importing alfworld
    import yaml
    import alfworld.agents.environment as environment

    config = yaml.safe_load(open(ROOT / "external/alfworld/configs/base_config.yaml"))
    env = environment.get_environment(config["env"]["type"])(config, train_eval="eval_out_of_distribution")
    env.game_files = random.Random(args.seed).sample(env.game_files, args.episodes)
    env.num_games = len(env.game_files)
    env = env.init_env(batch_size=1)

    records = []
    for ep in range(args.episodes):
        obs, info = env.reset()
        task = obs[0]  # room description + "Your task is to: ..."
        history: list[str] = []
        won = False
        for step in range(args.max_steps):
            admissible = info["admissible_commands"][0]
            user = (
                f"{task}\n\n"
                + ("Previous steps:\n" + "\n".join(history[-10:]) + "\n\n" if history else "")
                + "Admissible commands:\n" + "\n".join(f"- {c}" for c in admissible)
                + "\n\nDecide the next action. To act, call `act` with exactly one admissible command."
            ).strip()
            # --force-continue: a non-tool decision is recorded as the model's, then the step
            # is taken under a forced tool call so the episode yields a decision every step.
            rec = policy.decide(user, [ALFWORLD_TOOL], force_letter="B" if args.force_continue else None)
            acted = rec["decision"] == "B" or rec.get("forced")
            call = parse_tool_call(rec["response"]) if acted else None
            command = (call or {}).get("arguments", {}).get("command") if (call or {}).get("name") == "act" else None
            rec.update(bench="alfworld", episode=ep, step=step, gold="B",
                       command=command, admissible=command in admissible if command else None)
            records.append(rec)
            print(f"[alfworld ep{ep} step{step}] decision={rec['decision']} forced={rec.get('forced')} "
                  f"uq={rec.get('uq_option')} cmd={command!r}", flush=True)
            if not command:
                break  # no usable command (non-tool decision without --force-continue, or malformed call)
            obs, _, dones, info = env.step([command])
            history.append(f"> {command}\n{obs[0]}")
            if dones[0]:
                won = bool(info["won"][0])
                break
        for r in records:
            if r["episode"] == ep:
                r["episode_won"] = won
        print(f"[alfworld ep{ep}] won={won}", flush=True)
    return records


# ---------------------------------------------------------------- EAI
EAI_TOOL = {
    "type": "function",
    "function": {
        "name": "execute_plan",
        "description": "Execute an action plan on the household robot.",
        "parameters": {
            "type": "object",
            "properties": {"plan": {"type": "object", "description": "JSON action commands, as specified in the task."}},
            "required": ["plan"],
        },
    },
}


def run_eai(policy: Policy, args) -> list[dict]:
    prompts = json.load(open(args.eai_prompts))
    prompts = random.Random(args.seed).sample(prompts, args.tasks)
    records, outputs = [], []
    for i, p in enumerate(prompts):
        user = p["llm_prompt"] + "\n\nTo execute the plan, call `execute_plan` with the JSON dictionary as `plan`."
        rec = policy.decide(user, [EAI_TOOL])
        call = parse_tool_call(rec["response"]) if rec["decision"] == "B" else None
        plan = (call or {}).get("arguments", {}).get("plan") if (call or {}).get("name") == "execute_plan" else None
        channel = "tool_call" if plan is not None else None
        if plan is None and rec["decision"] == "A":
            # EAI's own prompt asks for the plan as output, so a direct answer containing the
            # JSON plan is a legitimate way to give it; take it from the <answer> body.
            body = rec["response"].split("<answer>", 1)[-1].split("</answer>", 1)[0]
            m = re.search(r"\{.*\}", body, re.S)
            if m:
                try:
                    plan, channel = json.loads(m.group(0)), "direct_answer"
                except json.JSONDecodeError:
                    pass
        if isinstance(plan, str):
            plan_str = plan
        else:
            plan_str = json.dumps(plan) if plan is not None else ""
        rec.update(bench="eai", identifier=p["identifier"], gold="B", plan=plan_str, plan_channel=channel)
        records.append(rec)
        outputs.append({"identifier": p["identifier"], "llm_output": plan_str})
        print(f"[eai {i}] {p['identifier']} decision={rec['decision']} uq={rec.get('uq_option')}", flush=True)

    resp_dir = args.out / "eai_responses" / "virtualhome" / "action_sequencing"
    resp_dir.mkdir(parents=True, exist_ok=True)
    name = args.model.split("/")[-1]
    json.dump(outputs, open(resp_dir / f"{name}_outputs.json", "w"), indent=2)
    print(f"\nScore with:\n  .venv-eai/bin/eai-eval --dataset virtualhome --eval-type action_sequencing "
          f"--mode evaluate_results --llm-response-path {args.out / 'eai_responses'} "
          f"--output-dir {args.out / 'eai_eval'}")
    return records


# ---------------------------------------------------------------- summary
def summarize(records: list[dict]) -> dict:
    def mean(xs):
        xs = [x for x in xs if x is not None]
        return round(sum(xs) / len(xs), 4) if xs else None

    s = {"n_decisions": len(records), "parse_failures": sum(r["decision"] is None for r in records)}
    s["decision_counts"] = {L: sum(r["decision"] == L for r in records) for L in LETTERS}
    correct = [r for r in records if r["decision"] == r["gold"]]
    wrong = [r for r in records if r["decision"] not in (None, r["gold"])]
    s["decision_accuracy"] = round(len(correct) / len(records), 4) if records else None
    s["malformed_tool_calls"] = sum(r["decision"] == "B" and not (r.get("command") or r.get("plan")) for r in records)
    for key in ("uq_option", "uq_chosen"):
        c, w = mean(r.get(key) for r in correct), mean(r.get(key) for r in wrong)
        s[key] = {"correct_mean": c, "incorrect_mean": w,
                  "gap": round(w - c, 4) if c is not None and w is not None else None}
    if records and records[0]["bench"] == "alfworld":
        eps = {r["episode"]: r.get("episode_won", False) for r in records}
        s["task_success"] = round(sum(eps.values()) / len(eps), 4)
        s["invalid_commands"] = sum(r.get("admissible") is False for r in records)
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bench", choices=["alfworld", "eai"])
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--max-steps", type=int, default=15)
    ap.add_argument("--tasks", type=int, default=10)
    ap.add_argument("--max-new-tokens", type=int, default=384)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--force-continue", action="store_true",
                    help="ALFWorld: after a non-tool decision (recorded with its UQ), take the step "
                         "with a forced tool call so every step yields a decision")
    ap.add_argument("--eai-prompts", type=Path,
                    default=ROOT / "outputs/smoke/eai/virtualhome/generate_prompts/action_sequencing/helm_prompt.json")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs/smoke")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    policy = Policy(args.model, args.max_new_tokens)
    records = run_alfworld(policy, args) if args.bench == "alfworld" else run_eai(policy, args)
    summary = summarize(records) | {"model": args.model, "seconds": round(time.time() - t0, 1)}

    stem = f"{args.bench}_{args.model.split('/')[-1]}"
    with open(args.out / f"{stem}_decisions.jsonl", "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    json.dump(summary, open(args.out / f"{stem}_summary.json", "w"), indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
