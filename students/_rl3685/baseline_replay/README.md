# One-million-round Covertype baseline replay

The eight files in `nbplus/` are exact Git blobs at Rachel Wong's revision `60dfd1e15b7098a232b9fc84bb1cbd6a550d0cc4`. The tree hash is `4f20a0acd2c8e2cc62ad38f2307d2ab1d30d45c6`. The bundle also includes the original `run_study.py`, `offset_nb2.py`, `nb3_followup.py`, and `prepare.py`. The new `replay_baselines.py` calls the original functions using your seed list and a separate output directory. [Wong's source](https://github.com/rchelwng/neuralbandit-plus/tree/60dfd1e15b7098a232b9fc84bb1cbd6a550d0cc4)

## Check seed 71 and run fresh seeds

Use the included pins in a Python 3.11 environment. The archived Windows x64 environment used CPython 3.11.1, NumPy 2.4.6, Numba 0.68.1, and llvmlite 0.50.0. From the extracted bundle, run

```sh
python -m pip install -r requirements.txt
python replay_baselines.py --check
python replay_baselines.py --seeds 83001 83002 83003 83004 83005 83006 83007 83008 --out fresh_83001_83008 --workers 4
```

The check compares the stream hash and starting row, the first two reward blocks for each policy, NB2's counters, and the first 2,000 aligned actions and offsets. It runs before the drift event. Cyclic and stationary NB2 archives omit actions. The weight array in a full file is the state after one million rounds.

The full command writes 72 NPZ files below `fresh_83001_83008/results/`. The `evaluation/` directory receives NB2 and aligned runs. The `nb3_followup/` directory receives NB3 runs. Use `--workers 1` in an environment that restricts multiprocessing. Compare loaded arrays across environments. Cross-machine bit equality is unverified. The native NB2 files include wall-clock `runtime`, which varies at each run.

The 1M Covertype evaluation used run seeds 71–78. The short single-change H4 follow-up used 171–178. The search found no Covertype or H4 run records for 82–89. An older detector stress test used those labels, along with all labels from 0 to 99, and generated synthetic input using `default_rng(70000 + seed)`. Its results are in `neuralbandit-drift/results/study/selection_stress.csv` inside `NeuralBandit_Complete_Project.zip`. The accompanying seed audit found no matches for the proposed range 83001–83008 in the checked run filenames, configurations, tables, code and logs.

## Inputs and simulator settings

The included prepared `data/covtype.npz` has SHA-256 `c60233749c658b732d660a00e6b4941985d8df736d7563543380b09cb68287e0`. It is the transformed version of Jock Blackard's UCI Covertype dataset, distributed under CC BY 4.0. [Dataset and attribution](https://doi.org/10.24432/C50K5N) · [License](https://creativecommons.org/licenses/by/4.0/)

For run seed `s`, `np.random.default_rng(1_000_003+s)` draws the row permutation and then the start. Policies use `7919*s+17`. Each run uses 1,000,000 rounds, blocks of 1,000, seven actions, and 94 features. The 15 neural configurations have widths `[1,1,1,5,5,5,25,25,25,50,50,50,100,100,100]` and rates `[0.01,0.1,1.0]*5`. Action exploration is `0.005`, model exploration is `0.1`, and the neural updates use `ips_clip=100`. Standard EXP3 uses `alpha=0`. The upstream runner also passes `p_drop=0.1`, `min_h_drop=25`, and `S=4`. Epsilon exploration leaves those dropout settings inactive.

| Condition | Ordinary NB2 | Aligned NB2 | NB3 |
| --- | --- | --- | --- |
| Stationary | `algos.run` with `drift="none"` sets the kernel period to 0. | `run_nb2` with `period=0`, `mapping_kind=0`, `adaptive=True`. | `algos.run` with `drift="none"` sets the kernel period to 0. |
| Cyclic | `algos.run` with `drift="abrupt"`, `period=500000`. | `run_nb2` with `period=500000`, `mapping_kind=0`, `adaptive=True`. | `algos.run` with `drift="abrupt"`, `period=500000`. |
| Swap | `run_nb2` with `period=500000`, `mapping_kind=1`, `adaptive=False`. | `run_nb2` with `period=500000`, `mapping_kind=1`, `adaptive=True`. | `replay_rows` sends the ordered features and precomputed targets to the native kernel with `order=arange(1_000_000)`, `start=0`, and `period=0`. |

All `run_nb2` calls receive `switch_probability=1e-5` and `power=0.35`. The mapping starts at the identity and clips predicted scores to `[0.02,0.98]`. At zero-based round 500,000 the rotation changes each label `c` to `(c+1)%7`, and the swap exchanges labels 0 and 1. The alignment filter always considers circular offsets. The `mapping_kind` argument selects the simulated label change.

NB3 uses Wong's committee in mode 2. It draws one EXP3 model per arm and credits all seven selectors with the observed reward, weighted by their own model-selection probabilities (`nb3_reward="all"`). The neural predictors train the played arm using each model's own epsilon-greedy choice probability (`prop="own"`). For swap, the driver maps only the second half's targets through `[1,0,2,3,4,5,6]`. It validates those labels against the aligned run's saved actions and reward counts before calling NB3.

## Output fields

| File | Fields |
| --- | --- |
| `stationary_nb2_{seed}.npz` and `cyclic_nb2_{seed}.npz` | `rew` counts correct played actions per block. `sel[b,m]` counts how often EXP3 chose model `m` in block `b`. `corr[b,m]` counts how often model `m`'s greedy prediction matched the target, including rounds when another model was chosen. `w` is the final normalized EXP3 array of shape `(1,15)`. Additional keys are `block`, `T`, `period`, `K`, `runtime`, `seed`, `order_sha`, and `start`. |
| `swap_nb2_{seed}.npz` and all aligned `{condition}_offset_{seed}.npz` files | `rew`, per-round `actions` and `offsets`, final EXP3 weights `w` of shape `(15,)`, `order_sha`, and `start`. Ordinary NB2 has zero offsets. |
| `long_{condition}_{seed}.npz` | `nb3` contains the 1,000 reward counts. `order_sha` and `start` identify the stream. |

The existing cyclic EXP3.S control uses `alpha=1e-6`. The fresh command runs standard NB2, NB3, and Aligned NB2.
