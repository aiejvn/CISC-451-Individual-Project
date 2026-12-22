# Does Uncertainty-Aligned RL Transfer to Embodied Agents?

Replication package for the CISC 451 report *Does Uncertainty-Aligned RL Transfer to Embodied Agents? Extending TRUST to Embodied Tool-Calling Decisions*.

The report evaluates two agents on ALFWorld and EAI VirtualHome, recording every decision, its action and nine uncertainty signals:
- the **baseline** (outcome-only GRPO)
- the **final** TRUST + GRPO agent

This repository reproduces the report's evaluation results from those recorded outputs: its generated tables and figure, and every result quoted in its text. It needs only a CPU and Python. Training and evaluation needed GPUs and are not included.

## Reproduce

Requires Python 3.9+.

```bash
git clone https://github.com/aiejvn/CISC-451-Individual-Project && cd CISC-451-Individual-Project
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt   # matplotlib (tables, figure), pyarrow (training-set counts)
.venv/bin/python src/reproduce.py
```

`src/reproduce.py` takes about a minute and writes everything to `reproduced/`:

1. **Analysis.** From the raw records it computes:
   - the uncertainty-separation analysis: the AUROC of each signal, with bootstrap CIs (`uq_separation_*`)
   - per-signal detail (`separation_detail.*`)
   - per-task results (`task_results.*`)

   This step uses only the standard library.
2. **Tables and figure.** `src/make_figures.py` writes the report's generated tables (`tables/*.tex`) and figure (`images/auroc_signals.png`). Each table file holds only the LaTeX `tabular` block, which is the computed content; the captions, labels and layout are the report's own and are not generated. Without matplotlib, this step is skipped with a note.
3. **Quoted results.** `src/paper_numbers.py` lists every result quoted in the report's text, by section, in `paper_numbers.txt`.

Output is deterministic, and the figure carries no timestamp.

### Where each result comes from

| In the report | Output | Computed from |
|---|---|---|
| Table `tab:main` | `reproduced/tables/main_results.tex` | `data/evals/*/`, `reproduced/task_results.csv` |
| Table `tab:signals_res` | `reproduced/tables/signals.tex` | `reproduced/uq_separation_action.json`, `reproduced/separation_detail.csv` |
| Table `tab:dec_auroc` | `reproduced/tables/decision_auroc.tex` | `reproduced/uq_separation_decision.json` |
| Tables `tab:alfworld_games`, `tab:eai_tasks` (appendix) | `reproduced/tables/alfworld_games.tex`, `eai_tasks.tex` | `data/evals/final-TRUST/` |
| Fig. `fig:auroc` | `reproduced/images/auroc_signals.png` | `reproduced/uq_separation_action.json` |
| Results quoted in the text; unscored EAI tasks (appendix) | `reproduced/paper_numbers.txt` | all of the above |
| Table `tab:data`, CM2 column; label counts in the text | `reproduced/paper_numbers.txt` | `data/training/` |
| Table `tab:data`, ALFWorld and EAI columns | not reproduced | the public ALFWorld and EAI benchmarks |
| Table `tab:train` (training configuration) | `reproduced/paper_numbers.txt` | `train/base_config.yaml`; step count and GPU-hours are not reproduced (training logs, not included) |

## Layout

| Path | Contents |
|---|---|
| `src/reproduce.py` | entry point: analysis, then tables and figure, then quoted results |
| `src/analyze_uq_separation.py` | AUROC of each uncertainty signal as a detector of invalid actions / wrong decisions, with 95% bootstrap CIs (1,000 resamples) |
| `src/separation_detail.py` | per-signal means, medians and selective validity (K50) |
| `src/join_eai_success.py` | parse EAI's evaluator log for per-task goal success |
| `src/make_figures.py` | the report's generated tables and figure |
| `src/paper_numbers.py` | the results quoted in the report's text |
| `data/evals/` | the recorded evaluation outputs (14 MB), described below |
| `data/training/` | the labeled, balanced CM2 training data the TRUST agent was trained on (75 MB), described below |

## Data

`data/evals/base-outcome-only/` holds the baseline agent and `data/evals/final-TRUST/` the final TRUST + GRPO agent. Both were evaluated on 60 ALFWorld *valid_unseen* games and 200 EAI VirtualHome action-sequencing tasks, with seed 0; the task IDs are listed in the report's appendix. The files are as recorded, and their names keep the model IDs used at evaluation time. Each directory contains:

- `*_decisions.jsonl`: one record per decision, with the decision letter (A answer, B tool call, C ask, D decline), the action (an ALFWorld command or EAI plan), admissibility, and every uncertainty signal with its cost.
- `alfworld_*_episodes.jsonl`: per-episode ALFWorld outcomes and transcripts.
- `eai_*_episodes.jsonl`, `eai_responses/`: the EAI prompts and responses.
- `eai_eval/**/error_info.json`, `logs/action_sequencing_eval_*.log`: output of EAI's official evaluator (executability, error type, goal success).
- `*_summary.json`: summaries written during the run.

EAI's evaluator did not score 17 of the 200 tasks (marked in the appendix), so all EAI results are over the remaining 183.

The records contain prompts from ALFWorld and EAI, and model outputs.

### Training data

`data/training/` holds the training data exactly as it was passed to the trainer. It is the CM2 RL tool-use set (Zhang et al., arXiv:2602.12268), with key turns labeled by an LLM and then balanced as described in the report's data section.

| File | Rows | Used as |
|---|---|---|
| `cm2_aug_only_balanced_train.parquet` | 4,611 conversations | training set (one epoch) |
| `cm2_aug_only_balanced_train_split_val.parquet` | 64 conversations | held out from the balanced set |
| `cm2_aug_only_balanced_val.parquet` | 310 conversations | validation set |
| `cm2_labeled_keyturns.jsonl` | 8,129 conversations | the labeled set before balancing, reduced to each conversation's checklist count and key-turn labels (the full file is 113 MB) |

Each parquet row has these columns:
- `messages`, `tools`: the conversation and its tool schemas (JSON strings).
- `checklists`: CM2's checklist items, which are scored by the judge.
- `extra_info`: the TRUST key-turn labels, in `extra_info.when2call_annotations`. Each label gives the turn, the correct action (`gt_action`: A answer, B tool call, C ask, D decline), the target uncertainty level (`uq_target_type`) and a target answer.

The training set has 9,168 labeled key turns. When2Call data was not mixed in. To read the files, use e.g. `pandas.read_parquet` (needs `pyarrow`); `src/reproduce.py` does not use them.

Model weights and training logs are not included.

## Training

`train/train_2xh200.sh` trains Qwen3-8B with TRUST GRPO or with outcome-only GRPO, on one node with 2× NVIDIA H200. GPU 0 runs the policy (training and rollouts), and GPU 1 runs the Qwen3-30B-A3B-Instruct-2507 FP8 judge. Both runs use the shipped `data/training/` set and the configuration in `train/base_config.yaml`.

```bash
bash train/train_2xh200.sh setup     # clone TRUST at the pinned commit, apply train/trust.patch, download models
bash train/train_2xh200.sh trust     # TRUST GRPO: checklist reward + key-turn decision reward
bash train/train_2xh200.sh outcome   # outcome-only GRPO: checklist reward only
```

The script needs a Python environment with TRUST's requirements, SGLang and the Hugging Face CLI. `train/trust.patch` holds every change our run made to the TRUST code. Outputs go to `outputs/`.

## License

Apache-2.0 (`LICENSE`). Third-party benchmarks and models are under their own licenses.
