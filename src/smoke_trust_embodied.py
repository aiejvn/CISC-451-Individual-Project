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
import math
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
    def __init__(self, model_name: str, max_new_tokens: int, device: str = "cuda"):
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, dtype=torch.bfloat16, device_map=device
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
    def _generate(self, text: str, max_new_tokens: int, stop: list[str], scores: bool = False):
        """Greedy continuation. With scores=True also returns token-level stats of the generated
        tokens (from raw logits): mean NLL of the chosen tokens, mean and max predictive entropy."""
        ids = self.tok(text, return_tensors="pt", add_special_tokens=False).to(self.model.device)
        g = self.model.generate(**ids, max_new_tokens=max_new_tokens, do_sample=False,
                                stop_strings=stop, tokenizer=self.tok,
                                output_logits=scores, return_dict_in_generate=True)
        new = g.sequences[0, ids.input_ids.shape[1]:]
        text_out = self.tok.decode(new, skip_special_tokens=True)
        if not scores:
            return text_out
        logp = torch.log_softmax(torch.stack(g.logits, 0)[:, 0].float(), -1)  # (T, V)
        nll = -logp.gather(1, new[: logp.shape[0], None]).squeeze(1)
        ent = -(logp.exp() * logp).sum(-1)
        stats = {"tokens": int(new.numel()), "nll_mean": float(nll.mean()) if nll.numel() else None,
                 "ent_mean": float(ent.mean()) if ent.numel() else None,
                 "ent_max": float(ent.max()) if ent.numel() else None}
        return text_out, stats

    @torch.no_grad()
    def _sample(self, texts: list[str], max_new_tokens: int, stop: list[str], temperature: float,
                num_return_sequences: int = 1) -> tuple[list[str], int]:
        """Batched sampled continuations (left padding). Returns texts cut at the stop string and the
        number of generated tokens (for the cost accounting)."""
        self.tok.padding_side = "left"
        enc = self.tok(texts, return_tensors="pt", add_special_tokens=False, padding=True).to(self.model.device)
        g = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=True, temperature=temperature,
                                top_p=1.0, top_k=0, num_return_sequences=num_return_sequences,
                                stop_strings=stop, tokenizer=self.tok)
        new = g[:, enc.input_ids.shape[1]:]
        out = []
        for row in self.tok.batch_decode(new, skip_special_tokens=True):
            for st in stop:
                if st in row:
                    row = row.split(st)[0] + st
                    break
            out.append(row)
        n_tok = int((new != self.tok.pad_token_id).sum())
        return out, n_tok

    @torch.no_grad()
    def sample_decisions(self, prompt: str, k: int, temperature: float) -> tuple[list[tuple], int]:
        """K free samples of the whole two-stage decode (decision, then answer) from the same state.
        Returns [(letter or None, response)] and the generated-token count."""
        think_prefix = "<think>source="
        thinks, n1 = self._sample([prompt + think_prefix], 96, ["</think>"], temperature, k)
        labels = [f"{ACTIONS[L]}<{L}>" for L in LETTERS]
        letters, heads = [], []
        for t in thinks:
            t = t.split("</think>")[0]
            m = re.search(r"suggested_action\s*=\s*(direct_answer|tool_call|request_for_info|cannot_answer)", t)
            L = LETTERS[list(ACTIONS.values()).index(m.group(1))] if m else None
            letters.append(L)
            if L:
                head = f"{think_prefix}{t.rstrip()}</think>\n{labels[LETTERS.index(L)]}\n<answer>\n"
                heads.append(head + ("<tool_call>\n" if L == "B" else ""))
        answers, n2 = self._sample([prompt + h for h in heads], self.max_new_tokens, ["</answer>"], temperature) \
            if heads else ([], 0)
        out, it = [], iter(zip(heads, answers))
        for L in letters:
            if L is None:
                out.append((None, ""))
            else:
                h, a = next(it)
                out.append((L, h.split("</think>")[1] + a))
        return out, n1 + n2

    @torch.no_grad()
    def verbal_confidence(self, user: str, tools: list[dict], response: str) -> tuple[float | None, int]:
        """Ask for a 0-100 confidence in the action just given (one extra short greedy turn)."""
        prompt = self.tok.apply_chat_template(
            [{"role": "system", "content": self.system}, {"role": "user", "content": user},
             {"role": "assistant", "content": response},
             {"role": "user", "content": "How confident are you, from 0 to 100, that the action you just "
                                         "chose is correct? Reply with a number only."}],
            tools=tools, add_generation_prompt=True, tokenize=False, enable_thinking=False,
        )
        out = self._generate(prompt, 8, ["\n"])
        m = re.search(r"\d+(?:\.\d+)?", out)
        return (min(float(m.group(0)), 100.0) if m else None), len(self.tok(out).input_ids)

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
        t0 = time.perf_counter()
        think = self._generate(prompt + think_prefix, 96, ["</think>"])
        think = think.split("</think>")[0]
        rec = {"think": "source=" + think, "_prompt": prompt, "cost": {}}

        m = re.search(r"suggested_action\s*=\s*(direct_answer|tool_call|request_for_info|cannot_answer)", think)
        if not m:
            rec.update(decision=None, uq_option=None, uq_chosen=None, response="")
            return rec
        letter = LETTERS[list(ACTIONS.values()).index(m.group(1))]
        rec["decision"] = letter

        # Decision point: right before the action name inside <think>.
        labels = [f"{ACTIONS[L]}<{L}>" for L in LETTERS]
        before = prompt + think_prefix + think[:m.start()] + "suggested_action"
        t1 = time.perf_counter()
        opt = self.option_logprobs(before, ["=" + l for l in labels])
        rec["cost"]["ppl_s"] = round(time.perf_counter() - t1, 3)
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
        answer, st = self._generate(prompt + head, self.max_new_tokens, ["</answer>"], scores=True)
        rec["response"] = head[len("<think>"):].split("</think>")[1] + answer
        # token-level signals of the greedy answer (the action text), nearly free
        rec.update(ans_tokens=st["tokens"], ans_nll_mean=st["nll_mean"], ans_ent_mean=st["ent_mean"],
                   ans_ent_max=st["ent_max"])
        rec["cost"]["greedy_s"] = round(time.perf_counter() - t0 - rec["cost"]["ppl_s"], 3)
        return rec


def entropy(counts: list[int]) -> float:
    n = sum(counts)
    return max(0.0, -sum(c / n * math.log(c / n) for c in counts if c)) if n else 0.0


def add_sampling_signals(policy: "Policy", rec: dict, classify, args, user: str, tools: list[dict]) -> None:
    """Sampling-based and verbalized uncertainty at this decision state (the greedy trajectory's state;
    samples don't advance the environment). Semantic classes come from `classify(letter, response)`:
    the action the sample would execute, normalized, so equal actions share a class."""
    prompt = rec["_prompt"]
    if args.uq_samples > 0:
        t0 = time.perf_counter()
        samples, n_tok = policy.sample_decisions(prompt, args.uq_samples, args.uq_temperature)
        classes = [classify(L, r) for L, r in samples]
        own = rec.get("decision")  # the model's own decision, even when the step was forced
        greedy = classify(own, rec["response"]) if not rec.get("forced") else own
        counts = list(__import__("collections").Counter(classes).values())
        rec.update(
            sample_classes=classes, greedy_class=greedy,
            se_entropy=entropy(counts),                                   # discrete semantic entropy
            sample_disagree=1 - sum(c == greedy for c in classes) / len(classes),
            letter_entropy=entropy(list(__import__("collections").Counter(L for L, _ in samples).values())),
        )
        rec["cost"].update(sample_s=round(time.perf_counter() - t0, 3), sample_tokens=n_tok)
    if args.verbalized and rec.get("decision"):
        t0 = time.perf_counter()
        conf, n_tok = policy.verbal_confidence(user, tools, rec["response"])
        rec.update(verbal_conf=conf, uq_verbal=None if conf is None else 1 - conf / 100)
        rec["cost"].update(verbal_s=round(time.perf_counter() - t0, 3), verbal_tokens=n_tok)


def alfworld_class(letter: str | None, response: str) -> str:
    if letter != "B":
        return str(letter)
    call = parse_tool_call(response) or {}
    cmd = call.get("arguments", {}).get("command") if call.get("name") == "act" else None
    return f"B:{cmd.strip().lower()}" if isinstance(cmd, str) and cmd.strip() else "B:<malformed>"


def eai_plan(letter: str | None, response: str):
    """The plan a decision would execute: an execute_plan call, or a JSON plan in a direct answer."""
    if letter == "B":
        call = parse_tool_call(response) or {}
        if call.get("name") == "execute_plan":
            return call.get("arguments", {}).get("plan"), "tool_call"
    if letter == "A":
        body = response.split("<answer>", 1)[-1].split("</answer>", 1)[0]
        m = re.search(r"\{.*\}", body, re.S)
        if m:
            try:
                return json.loads(m.group(0)), "direct_answer"
            except json.JSONDecodeError:
                pass
    return None, None


def eai_class(letter: str | None, response: str) -> str:
    plan, _ = eai_plan(letter, response)
    if isinstance(plan, str):
        try:
            plan = json.loads(plan)
        except json.JSONDecodeError:
            return f"PLAN:{plan.strip()}"
    if plan is not None:
        return "PLAN:" + json.dumps(plan)  # key order is the step order in EAI plans: keep it
    return f"{letter}:<noplan>"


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
    env.game_files = env.game_files[args.shard::args.num_shards]  # same games overall for any shard count
    args.episodes = len(env.game_files)
    env.num_games = len(env.game_files)
    env = env.init_env(batch_size=1)

    records = []
    for ep in range(args.episodes):
        obs, info = env.reset()
        task = obs[0]  # room description + "Your task is to: ..."
        gamefile = (info.get("extra.gamefile") or [None])[0]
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
            add_sampling_signals(policy, rec, alfworld_class, args, user, [ALFWORLD_TOOL])
            rec.pop("_prompt", None)
            rec.update(bench="alfworld", episode=ep, step=step, gold="B", gamefile=gamefile, admissible_commands=admissible,
                       command=command, admissible=command in admissible if command else None)
            records.append(rec)
            print(f"[alfworld ep{ep} step{step}] decision={rec['decision']} forced={rec.get('forced')} "
                  f"uq={rec.get('uq_option')} cmd={command!r}", flush=True)
            if not command:
                break  # no usable command (non-tool decision without --force-continue, or malformed call)
            obs, _, dones, info = env.step([command])
            rec["observation"] = obs[0]  # environment feedback to this command
            history.append(f"> {command}\n{obs[0]}")
            if dones[0]:
                won = bool(info["won"][0])
                break
        for r in records:
            if r["episode"] == ep:
                r["episode_won"] = won
        print(f"[alfworld ep{ep}] won={won}", flush=True)
    args.episode_records = []
    for ep in range(args.episodes):
        steps = [r for r in records if r["episode"] == ep]
        args.episode_records.append({
            "bench": "alfworld", "split": "valid_unseen (eval_out_of_distribution)", "model": args.model,
            "seed": args.seed, "episode": ep, "task_id": _rel_task_id(steps[0].get("gamefile")) if steps else None,
            "success": bool(steps and steps[0].get("episode_won")), "n_steps": len(steps),
            "transcript": steps,  # per step: prompt-side decision, UQ, response, command, admissibility, observation
        })
    return records


def _rel_task_id(gamefile: str | None) -> str | None:
    """Game path relative to json_2.1.1/, stable across machines."""
    if not gamefile:
        return None
    return gamefile.split("json_2.1.1/", 1)[-1]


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
    prompts = random.Random(args.seed).sample(prompts, args.tasks)[args.shard::args.num_shards]
    records, outputs = [], []
    for i, p in enumerate(prompts):
        user = p["llm_prompt"] + "\n\nTo execute the plan, call `execute_plan` with the JSON dictionary as `plan`."
        rec = policy.decide(user, [EAI_TOOL])
        add_sampling_signals(policy, rec, eai_class, args, user, [EAI_TOOL])
        rec.pop("_prompt", None)
        # EAI's own prompt asks for the plan as output, so a direct answer containing the
        # JSON plan is a legitimate way to give it (eai_plan takes it from the <answer> body).
        plan, channel = eai_plan(rec["decision"], rec["response"])
        if isinstance(plan, str):
            plan_str = plan
        else:
            plan_str = json.dumps(plan) if plan is not None else ""
        rec.update(bench="eai", identifier=p["identifier"], gold="B", plan=plan_str, plan_channel=channel,
                   prompt=user)
        records.append(rec)
        outputs.append({"identifier": p["identifier"], "llm_output": plan_str})
        print(f"[eai {i}] {p['identifier']} decision={rec['decision']} uq={rec.get('uq_option')}", flush=True)

    # success comes from eai-eval (scored afterwards); join_eai_success() fills it into the episodes file
    args.episode_records = [{
        "bench": "eai", "split": "virtualhome/action_sequencing", "model": args.model, "seed": args.seed,
        "task_id": r["identifier"], "success": None, "executable": None, "transcript": [r],
    } for r in records]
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
    ap.add_argument("--device", default="cuda", help="cuda, or cpu to run beside a job that fills the GPU")
    ap.add_argument("--uq-samples", type=int, default=0,
                    help="K free samples per decision for sampling-based / semantic-entropy signals (0 = off)")
    ap.add_argument("--uq-temperature", type=float, default=1.0)
    ap.add_argument("--shard", type=int, default=0, help="run only every num_shards-th episode/task, from this one")
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--verbalized", action="store_true", help="also ask for a 0-100 verbalized confidence")
    ap.add_argument("--force-continue", action="store_true",
                    help="ALFWorld: after a non-tool decision (recorded with its UQ), take the step "
                         "with a forced tool call so every step yields a decision")
    ap.add_argument("--eai-prompts", type=Path,
                    default=ROOT / "outputs/smoke/eai/virtualhome/generate_prompts/action_sequencing/helm_prompt.json")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs/smoke")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    policy = Policy(args.model, args.max_new_tokens, args.device)
    records = run_alfworld(policy, args) if args.bench == "alfworld" else run_eai(policy, args)
    summary = summarize(records) | {"model": args.model, "seconds": round(time.time() - t0, 1)}

    stem = f"{args.bench}_{args.model.split('/')[-1]}"
    with open(args.out / f"{stem}_decisions.jsonl", "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    json.dump(summary, open(args.out / f"{stem}_summary.json", "w"), indent=2)
    # one record per episode (ALFWorld) or task (EAI), for the replication package
    with open(args.out / f"{stem}_episodes.jsonl", "w") as f:
        for e in getattr(args, "episode_records", []):
            f.write(json.dumps(e) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
