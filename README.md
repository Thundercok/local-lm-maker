# local-lm-maker

**An easy way for anyone to make a small, private language model that runs on their own machine.**

> **Work in progress.** The method, the code for each experiment and the results are here. The easy part, one command per step, is not built yet. On requests written by people, the results are mixed (see [Results so far](#results-so-far)).

You pick one narrow job, such as sorting requests or turning a sentence into a tool call. A larger open model on your own computer writes the training examples, and you correct the hard ones. You end up with a small model for that job and a test result that tells you whether to use it. No cloud model is needed.

It makes specialists, not chatbots. If you want open-ended chat or questions over your documents, run an open model directly.

## How it works

| Step | What you do | Status |
|---|---|---|
| 1. Describe | Write down the job, its labels and its rules | Done by hand, per task |
| 2. Test first | Set real requests aside as a frozen test before making any training data | Done in the studies |
| 3. Data | A local teacher model (Qwen3-8B) writes and labels examples | Works on Apple Silicon |
| 4. Correct | Label the 30 to 90 cases the teacher gets wrong most | Studied with simulated labels only |
| 5. Train | Fine-tune a small open model (Qwen2.5-0.5B), or train a tiny one from scratch (about 2.5 M parameters, on a CPU) | Both work; fine-tuning scored higher but depends on the random seed |
| 6. Check | Compare it with simpler options on the frozen test, then use it or don't | Done in the studies |

The full recipe, with the cost of each step and the ideas that failed, is in [docs/RECIPE.md](docs/RECIPE.md).

## Results so far

| Question | Answer | Evidence |
|---|---|---|
| Does the recipe help on a routing task? | Yes, on a small synthetic test | 75.0% to 87.5% exact match, 80 items, p = 0.013 |
| Does it work when the model must also fill in arguments? | Partly | 58.5% for the small model, 70.75% for its teacher, 400 new synthetic items |
| Does it hold on real prompts? | **No** | 25.0% exact match on 128 logged prompts with automatic labels |
| Does the tiny model hold on requests written by people? | **Not yet** | On 400 [MASSIVE](https://github.com/alexa/massive) requests, label accuracy was 47.75% with teacher data and 58.0% without it. Two attempted fixes did not beat the version without teacher data on 213 new requests |
| Does fine-tuning a small open model do better? | **Yes, by how much depends on the seed** | On 386 [CLINC150](https://github.com/clinc/oos-eval) requests: 90.2%, 84.7% and 78.2% for three seeds, against 74.6% for the tiny model trained on the same data |

On the MASSIVE requests, the model trained on teacher data refused 130 of the 200 that needed a tool call. The model trained without it refused 49.

The CLINC150 test was written down in advance, with seed 42 (90.2%) as the one that counts. It is also the best of the three, and the weakest seed is not significantly better than the tiny model (p = 0.13). The seeds differ mostly on requests the model should turn down.

What fine-tuning costs, on an M1 with 16 GB:

| | Fine-tuned 0.5B model | Tiny model from scratch (3 combined) |
|---|---|---|
| Size on disk | about 310 MB | about 30 MB |
| Time per request | about 0.3 to 0.7 s | about 0.01 s |

Limits that apply to these numbers:

- No person labelled the data. The synthetic "human" labels were written by an AI agent following fixed rules, and the MASSIVE and CLINC150 labels come from rules applied to their own annotations.
- On MASSIVE and CLINC150 only the choice of tool, or the reason for refusing, is scored. The arguments are not.

More in [docs/REPORT.md](docs/REPORT.md).

## Try what exists today

You need Python 3.11 or newer. Training and the tests run on a CPU. The teacher steps use [MLX](https://github.com/ml-explore/mlx), so they need an Apple Silicon Mac; everything here was run on an M1 with 16 GB.

```bash
git clone https://github.com/Thundercok/local-lm-maker.git
cd local-lm-maker
python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pytest -q
```

Train and score the example model, which routes short requests, on the data in this repository:

```bash
.venv/bin/python -m tool_lm.train --out-dir runs/tool_lm_small --preset small --batch-size 32 --epochs 8 --lr 6e-4 --mask-prompt true --seed 42
.venv/bin/python -m tool_lm.eval --checkpoint runs/tool_lm_small/best.pt --out-dir runs/tool_lm_small/eval --compare-constrained
```

## Next

1. Make the fine-tuned model's score depend less on the random seed.
2. Score the arguments, not only the choice of tool, on requests written by people.
3. Put each step behind one command.

## Where things are

| Path | Contents |
|---|---|
| [`docs/START_HERE.md`](docs/START_HERE.md) | Start here: each question, its stage, its code, its evidence, and how to re-check it on a CPU |
| [`results/`](results/README.md) | Committed evidence of every finished stage (frozen tests, teacher labels, predictions, metrics) |
| [`docs/RECIPE.md`](docs/RECIPE.md) | The method, step by step, with costs |
| [`docs/REPORT.md`](docs/REPORT.md) | The experiments and their limits |
| [`docs/INTERNALS.md`](docs/INTERNALS.md) | Code layout, the learn-from-corrections loop, research tracks |
| [`tool_lm/`](tool_lm/) | The Python package. It keeps the project's earlier name |
| [`tool_lm/distill/`](tool_lm/distill/) | One script per experiment stage |
| [`s5/`](s5/) | A state-tracking stress test |
| [`archive/`](archive/h1_h7_20261221/README.md) | Earlier research on reasoning traces (H1 to H7), frozen |

This repository was called `tool-lm`, and `structured-multi-step-reasoning` before that. Old links redirect here.

## License

[MIT](LICENSE). MASSIVE is by FitzGerald et al. (2022), CC BY 4.0. CLINC150 is by Larson et al. (2019), CC BY 3.0. No data from either is included in this repository.
