# rl3685: Neural Bandit++ extension

**Project:** Contextual Bandit Learning under Class Label Changes: An Evaluation of Aligned NB2 and H4 on Forest Cover Data
**Course:** Deep Learning for Data Science
**Base paper:** NeuralBandit (Allesiardo, Féraud & Bouneffouf, ICONIP 2014)

## 1. Summary
NeuralBandit's committees (NB2, NB3) must relearn from scratch when the class labels of the task change. I first reproduced NeuralBandit on the Covertype task. I then tested two extensions over one million rounds with one label change: **aligned NB2**, which infers a cyclic relabeling from rewards alone, and **H4**, a committee of ridge-regression predictors that keep different amounts of history. In a confirmatory test on eight fresh seeds, **long-window H4** beat the original H4, NB2 and NB3 under fixed labels, one rotation and a two-label swap.

## 2. What I changed vs. NeuralBandit
- **Aligned NB2** (`aligned_nb2.py`, same as `baseline_replay/offset_nb2.py`): NB2's networks and EXP3 model selection are unchanged. I added a Bayesian filter over the 7 cyclic label offsets. After each reward it updates the offset weights from the networks' scores, and the policy plays the rotated NB2 action under the most likely offset. This changes the decision and update rule, not the architecture.
- **H4** (`h4.py`; vectorized in `h4_followup/h4_fast.py`): replaces the trained neural committee with ridge-regression reward predictors per action. Each uses the 94 raw features plus 16 fixed random tanh features and a bias (111 dimensions). Three predictors remember an action's last 64 rewards, its last 256, or its full history. H4 weights them by recent prediction error and explores with UCB and epsilon-greedy.
- **Long-window H4** (`h4_followup/h4_fast.py`, `h4_followup/run.py long`): the same policy with memories of 1,000, 10,000 and 100,000 rewards plus full history, and a slower error average (0.005 instead of 0.05).
- **Reproduction** (`reproduce_figure1.py`): an independent Numba implementation of NB2, NB3 and four baselines, used to check the original results.

## 3. Why I expected it to help
After a label change, every NB2 network keeps predicting the old labels, and the committee must relearn by trial and error. If the change is a relabeling with known structure, such as a rotation, the learner can instead infer which relabeling is active from the rewards. This follows earlier work on inferring a hidden state from bandit feedback (Hong et al., 2020, non-stationary latent bandits). For changes without known structure, old observations mislead once the reward relationship shifts (Russac et al., 2019, weighted linear bandits). A committee of predictors with different memory lengths can shift weight toward whichever memory currently predicts best. Longer windows then keep that adaptivity without discarding most of the feedback in a 500,000-round regime.

## 4. Setup and how to run my code
- Python version and dependencies: Python 3.11 (runs used CPython 3.11.1 on Windows x64); pinned versions in `requirements.txt` (numpy, scipy, matplotlib, numba, llvmlite); `environment.yml` for conda
- Install:
  ```bash
  pip install -r requirements.txt
  python -m zipfile -e records.zip records
  ```
- Run (reproduces the main result, Table 7, from the saved runs in seconds):
  ```bash
  python h4_followup/confirm_analyze.py
  ```
  `python build_results.py` rebuilds every other table and figure (about 15 s). To rerun the confirmatory simulations themselves, use `python h4_followup/run_confirm.py`.
- Random seed(s) used: 0, 1 and 2 for the Figure 1 reproduction; 71–78 for the one-million-round evaluation; 83001–83008 for the confirmatory test (fixed in advance in `h4_followup/confirmatory_protocol.json`). For run seed `s`, `numpy.random.default_rng(1_000_003 + s)` draws the stream.
- Approximate run time: analysis and tables, under a minute. One one-million-round simulation takes 10–20 minutes on one core. The full confirmatory set of 72 runs took about 8 hours on 8 cores.

## 5. Data
UCI Covertype (Blackard, 1998; 581,012 forest cells, 7 cover types; CC BY 4.0). Following the NeuralBandit paper, each of the 10 continuous columns is split into 5 equal-frequency bins and one-hot encoded, and the 4 wilderness and 40 soil indicators are kept. That gives 94 binary features with 12 active per row. The prepared file is `baseline_replay/data/covtype.npz`; `data/prepare_covtype.py` rebuilds it from the UCI archive.

Bandit problem: each round shows one forest cell (the **context**). The policy picks one of 7 cover types (the **actions**) and gets **reward** 1 if the pick is the true type, else 0. The true type is never revealed. Rows are replayed in a seeded shuffled order for one million rounds. At round 500,000 the labels either stay fixed, rotate once (every label c becomes (c+1) mod 7), or labels 0 and 1 swap.

## 6. Results
Whole-run accuracy (% correct over one million rounds) on the 8 confirmatory seeds (83001–83008):

| Method | Fixed labels | One rotation | Two-label swap |
|---|---|---|---|
| NeuralBandit NB2 (baseline) | 69.83 ± 0.39 | 67.48 ± 0.54 | 68.35 ± 0.48 |
| NeuralBandit NB3 (baseline) | 68.55 ± 0.90 | 66.41 ± 0.73 | 67.52 ± 0.68 |
| Aligned NB2 | 68.99 ± 1.22 | 69.00 ± 1.24 | 61.98 ± 2.40 |
| H4 (original memory) | 70.37 ± 0.08 | 67.62 ± 0.09 | 67.45 ± 0.05 |
| **Long-window H4** | **70.70 ± 0.08** | **70.23 ± 0.06** | **70.54 ± 0.06** |

Values are mean ± standard deviation over seeds. Of the 12 pre-registered paired comparisons (Bonferroni-adjusted 95% t intervals), 10 were confirmed. Long-window H4 beat the original H4, NB2 and NB3 in every condition, and aligned NB2 under the swap. Against aligned NB2 with fixed labels and with one rotation its lead was +1.71 and +1.23 points, but those intervals include zero. Full output: `results/long_window_h4/confirmatory_seeds83001-83008.txt`.

![Matched learning curves](results/figures/matched_learning.png)

The plot shows mean accuracy over the million rounds on seeds 71–78, with the label change at round 500,000. NB2 and NB3 fall to about 35–45% after a change and take about 100,000 rounds to recover. Aligned NB2 stays near 70% through the rotation but drops after the two-label swap. The original H4 learns fastest at the start but recovers slowly after a change; this is what motivated long-window H4.

## 7. Limitations
- Aligned NB2 assumes the change is a cyclic relabeling. When only two labels swap, it loses accuracy (61.98% vs. NB2's 68.35%).
- Long-window H4's settings were chosen after seeing seeds 71–78. The fresh-seed test guards against a lucky choice of seeds, but not against tuning to this one dataset.
- All seeds reuse the same forest cells; they vary only the start, shuffle and model draws. They cannot show how the results would change on another dataset.
- The feature cut points use all rows, as in the reference code; a live system would learn them from earlier data.
- The simulated changes alter only label codes; real changes may also alter which features predict a class.
- The original 2014 classifier's individual answers are unavailable, which limits how closely the historical curve can be checked.

## 8. References
- Allesiardo, Féraud & Bouneffouf (2014). A Neural Networks Committee for the Contextual Bandit Problem. ICONIP, LNCS 8834.
- Auer, Cesa-Bianchi, Freund & Schapire (2002). The Nonstochastic Multiarmed Bandit Problem. SIAM J. Comput. 32(1).
- Agrawal & Goyal (2013). Thompson Sampling for Contextual Bandits with Linear Payoffs. ICML.
- Chu, Li, Reyzin & Schapire (2011). Contextual Bandits with Linear Payoff Functions. AISTATS.
- Kakade, Shalev-Shwartz & Tewari (2008). Efficient Bandit Algorithms for Online Multiclass Prediction. ICML.
- Li, Chu, Langford & Schapire (2010). A Contextual-Bandit Approach to Personalized News Article Recommendation. WWW.
- Hong et al. (2020). Non-Stationary Latent Bandits. arXiv:2012.00386.
- Russac, Vernade & Cappé (2019). Weighted Linear Bandits for Non-Stationary Environments. NeurIPS.
- Blackard (1998). Covertype. UCI Machine Learning Repository. doi:10.24432/C50K5N.
- Reference code for NB2, NB3 and the baselines: [neuralbandit-plus, revision 60dfd1e](https://github.com/rchelwng/neuralbandit-plus/tree/60dfd1e15b7098a232b9fc84bb1cbd6a550d0cc4) (Wong, 2026), included unmodified in `baseline_replay/nbplus/`.

---

# Full code guide

## Checklist

| Item | Where |
| --- | --- |
| Complete source code | Top-level `*.py`, `baseline_replay/`, `h4_followup/`, `data/prepare_covtype.py` |
| README with setup and instructions | This file; `baseline_replay/README.md` documents the baseline drivers and output fields |
| Dataset / data preparation | `baseline_replay/data/covtype.npz` (prepared data), `data/prepare_covtype.py` (rebuilds it from the UCI archive) |
| Baseline implementation | `baseline_replay/nbplus/` (NB2, NB3, LinUCB, CTS, Banditron, random) and `reproduce_figure1.py` (independent reimplementation) |
| Experiment scripts and configurations | Scripts in the sections below; configurations in `configs/` and `h4_followup/jobs.txt` |
| Results, plots and tables | `results/` (figures, CSV tables, LaTeX table rows, long-window H4 tables); raw run records in `records.zip`, `confirmatory/results/` and `h4_followup/runs/` |
| Environment specification | `requirements.txt` (pinned), `environment.yml` (conda) |

## Layout

```
students/_rl3685/
  README.md  requirements.txt  environment.yml  LICENSE
  build_results.py        rebuild all tables, CSVs and figures from the saved runs
  reproduce_figure1.py    independent Numba simulator for the Figure 1 reproduction (6 policies)
  matched_results.py      matched one-million-round comparison of NB2, NB3, aligned NB2 and H4
  aligned_nb2.py          aligned NB2: NB2 plus an online filter over the 7 cyclic label offsets
  h4.py                   H4 reference implementation (ridge memories, memory-weighted committee)
  records.zip             saved runs of the paper: reproduction, evaluation seeds 71-78, H4, NB3, protocols
  data/prepare_covtype.py rebuild covtype.npz from the UCI archive and compare with the shipped copy
  configs/                every protocol and setting file used (copies, for browsing)
  baseline_replay/        baseline library (nbplus/), drivers, prepared data, seed-71 reference records
  h4_followup/            vectorized H4, run scripts, frozen confirmatory protocol and analysis, H4 runs
  confirmatory/results/   NB2, aligned NB2 and NB3 runs on the confirmatory seeds 83001-83008
  results/                figures, CSV tables, LaTeX table rows, long-window H4 result tables
```

## Setup

Use Python 3.11. The runs were made with CPython 3.11.1 on Windows x64.

```sh
python -m pip install -r requirements.txt
python -m zipfile -e records.zip records      # needed by h4_followup/ scripts
```

Run every command below from this folder.

## Data

The data is Jock Blackard's Covertype dataset from the UCI Machine Learning Repository (581,012 rows, 7 cover types), distributed under CC BY 4.0. [Data citation](https://doi.org/10.24432/C50K5N) · [License](https://creativecommons.org/licenses/by/4.0/)

Preparation follows the original NeuralBandit paper. Each of the 10 continuous columns is split into 5 equal-frequency bins and one-hot encoded. The 4 wilderness and 40 soil indicators are kept. Each row has 94 binary features with 12 active. The 7 cover types become labels 0–6.

The prepared file is shipped as `baseline_replay/data/covtype.npz` (SHA-256 `c60233749c658b732d660a00e6b4941985d8df736d7563543380b09cb68287e0`). An identical copy, `reconstruction/covtype.npz`, is inside `records.zip`. To rebuild it, download `covertype.zip` from the UCI page and run

```sh
python data/prepare_covtype.py covertype.zip
```

The script checks the archive hash, writes `data/covtype.npz` and reports whether its arrays match the shipped file.

**Streams.** For run seed `s`, `numpy.random.default_rng(1_000_003 + s)` draws a row permutation and then a random start. The stream replays the shuffled rows in a loop. Every method sees the same stream for a given seed, so comparisons are paired. A label change, if any, happens at round 500,000 of 1,000,000.

## Methods and baselines

| Method | Code | Notes |
| --- | --- | --- |
| Random, Banditron, LinUCB, CTS | `baseline_replay/nbplus/baselines.py`; reimplemented in `reproduce_figure1.py` | Figure 1 and Table 1 only |
| NB2 | `baseline_replay/nbplus/committee.py` (mode 1), driven by `baseline_replay/run_study.py` | 15 one-hidden-layer networks (widths 1–100, rates 0.01–1) selected by EXP3 |
| NB3 | `baseline_replay/nbplus/committee.py` (mode 2), driven by `baseline_replay/nb3_followup.py` | one EXP3 model selector per action |
| Aligned NB2 | `aligned_nb2.py` (same as `baseline_replay/offset_nb2.py`) | NB2 plus a Bayesian filter over the 7 cyclic label offsets, updated from each reward |
| H4 (original) | `h4.py`; vectorized in `h4_followup/h4_fast.py` | ridge predictors on 16 frozen tanh features + 94 raw features + bias (111 dims), memories 64, 256 and full, loss rate 0.05 |
| Long-window H4 | `h4_followup/h4_fast.py`, `h4_followup/run.py long ...` | memories 1,000, 10,000, 100,000 and full per action, loss rate 0.005 |

The `nbplus/` package is the reference implementation from a public NeuralBandit reproduction (Wong, revision [60dfd1e](https://github.com/rchelwng/neuralbandit-plus/tree/60dfd1e15b7098a232b9fc84bb1cbd6a550d0cc4)), included unmodified. `baseline_replay/SHA256SUMS` lists its file hashes. `reproduce_figure1.py` reimplements all six policies from the published settings without importing that code.

## Reproduce the results

### 1. Rebuild every table and figure from the saved runs (about 15 s)

```sh
python build_results.py
```

This reads `records.zip` and writes `rebuilt/`:
- `rebuilt/*.pdf`: Figure 1 (`figure1.pdf`), the alignment figure (`alignment.pdf`) and the matched learning curves (`matched_learning.pdf`)
- `rebuilt/results/*.csv` and `*.png`: seed-level and summary tables
- `rebuilt/tables/*.tex`: LaTeX rows of Tables 1–6

The copies in `results/` were produced by this command.

### 2. Quick correctness checks (under a minute)

```sh
python baseline_replay/replay_baselines.py --check
python h4_followup/run.py orig cyclic 71 2000
```

The first replays the start of seed 71 for NB2, aligned NB2 and NB3 and compares it with `baseline_replay/reference/`. The second runs 2,000 rounds of H4 and should print `match saved actions: 1.0` against the saved H4 run.

### 3. Figure 1 reproduction (long)

```sh
python reproduce_figure1.py records.zip fresh_runs --workers 4
python build_results.py --figure1-runs fresh_runs
```

This simulates 6 policies × 3 seeds (0, 1, 2) × 2 conditions (fixed labels, repeated rotations every 500,000 rounds) for 2.5 million rounds each. Use `--rounds`, `--seeds`, `--methods` or `--conditions` for a shorter run.

### 4. One-million-round evaluation, seeds 71–78

The saved records are in `records.zip` (`results/evaluation`, `results/nb3_followup`, `results/h4_long`). To rerun the baselines on these seeds:

```sh
python baseline_replay/replay_baselines.py --seeds 71 72 73 74 75 76 77 78 --out rerun_71_78 --workers 4
```

To rerun H4 on one stream, use `python h4_followup/run.py <orig|long> <stationary|cyclic|swap> <seed>`. A full 1M-round run takes 10–20 minutes per process. `h4_followup/jobs.txt` lists all exploratory H4 jobs. To print the exploratory long-window H4 tables (Bonferroni(6) paired t intervals), run

```sh
python h4_followup/analyze.py nb2 nb3 aligned h4 h4long
```

### 5. Confirmatory test of long-window H4, seeds 83001–83008

The settings, seeds, contrasts and analysis were frozen in `h4_followup/confirmatory_protocol.json` before any run. `h4_followup/confirmatory_protocol.sha256` holds the hashes of the protocol, `confirm_analyze.py`, `h4_fast.py` and `run.py`.

```sh
cd h4_followup && sha256sum -c confirmatory_protocol.sha256 && cd ..
python h4_followup/run_confirm.py       # 72 runs (24 baseline, 48 H4); about 8 hours on 8 cores
python h4_followup/confirm_analyze.py   # primary and secondary contrasts
python h4_followup/latex_rows.py        # LaTeX rows of Table 7
```

`run_confirm.py` writes baseline records to `confirmatory/results/` and H4 records to `h4_followup/runs/`. Both folders already contain the finished runs, so `confirm_analyze.py` and `latex_rows.py` work without rerunning.

The primary analysis compares the whole-run accuracy of long-window H4 with that of each of 4 methods (original H4, NB2, NB3, aligned NB2) in 3 conditions. That gives 12 paired t intervals at Bonferroni-adjusted 95%. A contrast is confirmed when the lower bound is above 0.

## Configurations

| File | Contents |
| --- | --- |
| `configs/evaluation_protocol.json` | seeds, rounds, conditions, aligned-NB2 filter settings, primary and secondary analyses for the 1M-round evaluation |
| `configs/figure1_reproduction_config.json` | Figure 1 reproduction settings |
| `configs/h4_settings.json` | frozen original H4 settings |
| `configs/baseline_replay_protocol.json` | NB2/NB3/aligned NB2 driver settings for the baseline replay |
| `configs/long_window_h4_confirmatory_protocol.json` | frozen confirmatory protocol (same as `h4_followup/confirmatory_protocol.json`) |
| `h4_followup/jobs.txt` | exploratory H4 job list (variant, condition, seed) |

The scripts read the originals, which live inside `records.zip`, `baseline_replay/` and `h4_followup/`. The files in `configs/` are copies for reading.

## Results

| Path | Contents |
| --- | --- |
| `results/figures/` | `figure1`, `alignment` and `matched_learning`, each as PDF and PNG |
| `results/csv/` | reproduction (`reproduction_*.csv`, `published_comparison.csv`, `curve_agreement.csv`, `same_seed_implementation_check.csv`, `wong_report_comparison.csv`), aligned NB2 evaluation (`evaluation_*.csv`, `seed_differences.csv`), matched comparison (`matched_accuracy.csv`, `matched_gains.csv`), short runs (`memory_transfer.csv`) |
| `results/tables/` | LaTeX rows of Tables 1–7 and `numbers.tex` (numbers quoted in the text) |
| `results/long_window_h4/` | `exploratory_seeds71-78.txt` and `confirmatory_seeds83001-83008.txt` (all windows and contrasts) |

Main findings (accuracy in %, mean over 8 seeds):

- **Reproduction.** With fixed labels, NB2 and NB3 reached 74.8 and 73.6 in the final 100,000 rounds, compared with the 76 and 73 published in 2014. Under repeated rotations NB2 beat NB3, the reverse of the published figure.
- **Aligned NB2.** With one rotation it made 22,751 more correct decisions than NB2 per million rounds (95% CI 15,861 to 29,642, 8/8 seeds). In the first 10,000 rounds after the rotation it scored 70.2, while NB2 scored 35.1. It lost accuracy when only two labels swapped.
- **Long-window H4, confirmatory seeds.** Whole-run accuracy was 70.70 with fixed labels, 70.23 with one rotation and 70.54 with the swap. Ten of the 12 primary contrasts were confirmed. Long-window H4 beat the original H4, NB2 and NB3 in all three conditions, and aligned NB2 under the swap (+8.56 points). It was not confirmed over aligned NB2 with fixed labels (+1.71 [−0.05, +3.47]) or with one rotation (+1.23 [−0.57, +3.02]).

## Run record format

Each run is an `.npz` file. `rew` holds 1,000 block counts of correct decisions (blocks of 1,000 rounds). Some files also hold `actions` (every played action), `offsets` (aligned NB2's inferred offset), `sel` (model-selection counts) and stream identifiers `order_sha` and `start`. NB3 files store the counts under `nb3`. `baseline_replay/README.md` documents every field.

## License

Code: see `LICENSE`. The `baseline_replay/nbplus/` files keep their original authorship. Data: UCI Covertype, CC BY 4.0.
