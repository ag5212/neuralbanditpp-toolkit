# NeuralBandit++: Averaging, Not Selecting

Code and results for *NeuralBandit++: Averaging, Not Selecting. A Reproduction and
Extension of the Neural Networks Committee*. The repository does three things:

1. **Reproduces NeuralBandit** (Allesiardo, Féraud and Bouneffouf, ICONIP 2014,
   [arXiv:1409.8191](https://arxiv.org/abs/1409.8191)) on Forest Cover Type, stationary and
   with label drift, including the update-rule study (paper, Section 3).
2. **Runs the extension, NeuralBandit++**: an averaged ensemble of identical networks trained
   with cross-entropy, against NB2, NB3, single networks, Neural UCB and Neural TS
   (Sections 4–5).
3. **Runs the ablations**: bootstrapping, ensemble size, capacity, exploration strategy and the
   update rule inside the ensemble (Section 6).
4. **Runs the Shuttle transfer experiment**: reuses the Cover Type hyperparameters on Statlog
   (Shuttle), in stationary and drift settings (Section 5.4).

Everything is NumPy with hand-written backpropagation, on CPU. All per-step rewards behind the
paper's tables are included in `results/`, so every table can be rebuilt without rerunning
anything (see [Rebuilding the tables](#rebuilding-the-tables-from-the-saved-results)).

## Setup

Requires **Python 3.13** (the standard build, not free-threaded).

```bash
python -m venv .venv
# Windows:      .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt
```

Run every command below from the repository root.

## Data

`data/X.npy` and `data/y.npy` are included. To rebuild them:

```bash
python prepare_data.py
```

This downloads Forest Cover Type from the UCI repository (dataset id 31), splits the 10
continuous variables into 5 equal-frequency bins each and keeps the 44 binary columns, which
gives 94 binary features with exactly 12 ones per row. It shifts the labels to 0–6, shuffles the
rows once with seed 42, and writes `X.npy`, `y.npy`, `columns.json` and `bin_edges.json`.

### Statlog (Shuttle) transfer data

The `shuttle_transfer/` folder includes the prepared Shuttle arrays:
`shuttle_X.npy`, `shuttle_y.npy`, and `shuttle_bin_edges.json`. To rebuild the data:

```bash
cd shuttle_transfer
python prepare_shuttle.py
```

The preparation script downloads the complete Statlog (Shuttle) ARFF from OpenML and encodes
each numeric attribute into 5 quintile bins, producing 37 binary inputs with 9 ones per row.
Labels 1–7 are shifted to 0–6. A local copy can also be used with
`python prepare_shuttle.py --csv path/to/shuttle.arff`.

## Protocol

- Each run replays the shuffled data in a loop from a start row chosen by the seed, for
  2.5M steps. The same seed gives every agent the same start row, so results are paired by seed.
- Evaluation seeds are 0–9. Every extension hyperparameter was tuned on the held-out seed 100,
  which is never used in reported results. Ablations also use seed 100.
- Regret is the sum of `0.93 − r_t`; accuracy is the mean reward over the last 100k steps.
- Drift: labels rotate every 500k steps (`y → (y + 1) mod 7`), giving four rotations.
  Recovery time is the number of steps after a rotation until the 10k-step moving accuracy is
  back to 90% of its level in the 10k steps before it. A rotation counts as not recovered if
  that does not happen before the next rotation or the end of the run.
- Each run saves `results/<folder>/<agent>_seed<k>.npy`, a uint8 array of per-step 0/1 rewards.
  The runners skip files that already exist, and write each file atomically. Delete a file to
  rerun it. Every runner takes `--workers N` (default 4), `--seeds ...` and `--dry-run`, which
  lists the jobs and whether each is already done.

## Part 1: reproduction (Section 3)

```bash
python run_reproduction.py --stationary   # Table 2: 6 agents x 10 seeds      -> results/stationary/
python run_reproduction.py --drift        # Table 4: same, with label drift   -> results/drift/
python run_reproduction.py --singles      # the 15 NB1 models alone, seed 0   -> results/single_models/
python run_reproduction.py --tune-baselines   # Banditron / LinUCB / CTS grids, seed 0 -> results/tuning_baselines/

python analysis/aggregate.py              # Table 2 + regret figure
python analysis/aggregate_drift.py        # Tables 4 and 6 + drift figure
```

Agents: Random, Banditron (γ = 0.01), LinUCB (α = 0.5), CTS (v = 0.1), and NB2 and NB3 with
15 NB1 models (hidden units {1, 5, 25, 50, 100} × learning rate {0.01, 0.1, 1}), γ = 0.005,
γ_model = 0.1, update rule A. Cost per run: about 30 s for Banditron, 13 min for NB2 and 18 min
for NB3; one 60-run setting takes about 1.5–2.5 h with 4 workers.

Choices for details the original paper leaves open (paper, Table 1): update rule A (Eq. 1 as
printed); constant 0.93 regret reference; baselines tuned on seed 0; sigmoid output, squared
error, no biases; quintile bins on the full dataset; all 15 NB2 models train the played action
with the acting model's P; NB3 updates only the played action's EXP3; shuffle seed 42.

### Update-rule study (Section 3.6, Table 3)

```bash
python run_update_rules.py                # NB2 and NB3 under rules B and C; stationary + drift; seeds 0-9
python run_update_rules.py --singles      # the 15 NB1 models under rules B and C, seed 0
python analysis/update_rule_table.py      # Table 3 -> results/update_rules/update_rule_table.md / .tex
python analysis/compare_rules.py          # Rule B vs A, per seed -> results/update_rules/rule_comparison.md
```

| Rule | What trains | Code |
|---|---|---|
| A (main) | played network, only when played = predicted; step `lr / P` | `neuralbandit/bandit.py` |
| B (capped) | played network on every play; step `lr · min(1/P, 10)` | `neuralbandit/update_rules.py` |
| C (standard weight) | played network on every play; step `lr` | `neuralbandit/update_rules.py` |

The 80 NB2/NB3 rule-study runs take about 6–7 h with 4 workers. Use `--rules` and `--settings` to run a subset.

## Part 2: NeuralBandit++ (Sections 4–5)

NeuralBandit++ (`ensce_g0.005_lr1`, "Ens-CE") averages 10 networks of 100 hidden units (lr 1)
that differ only in their initial weights. It plays the argmax of the mean output with
probability 1 − γ (γ = 0.005) and a uniformly random action otherwise. Every member trains the
played action's network on every round with step lr (Rule C), using binary cross-entropy.

```bash
# tuning, held-out seed 100
python run_extension.py --tune            # ensemble UCB bonus beta grid, 500k steps -> results/tuning/
python run_extension.py --tune-neural     # Neural UCB / TS nu x lambda grid, 500k   -> results/tuning/
python run_extension.py --drift-pilot     # cross-entropy / exploration variants under drift -> results/drift_pilot/

# evaluation, seeds 0-9
python run_extension.py --stationary      # Table 5 -> results/extension/
python run_extension.py --drift           # Table 6 (with run_reproduction.py --drift) -> results/drift/

python analysis/analyze_extension.py      # Table 5, paired comparisons, tuning grids, seed-100 ablations
python analysis/aggregate_drift.py        # Table 6
python analysis/analyze_drift.py          # per-segment accuracy, drift pilot, paired comparisons
python analysis/early_regret.py           # regret / mistakes at 10k, 25k and 100k steps (Section 5.2)
python diagnose_drift.py 7 6              # Gap B: dead arms of a squared-error network around each rotation
```

A 10-member ensemble run takes about 13.5 min, a single network about 2.5 min. Chosen
settings: Neural UCB ν = 0.01, λ = 1 and Neural TS ν = 0.01, λ = 0.1 (`NEURAL_FINAL` in
`run_extension.py`).

## Part 3: ablations (Section 6)

```bash
python run_ablations.py --long            # seed 100, 2.5M steps -> results/ablations/
python run_ablations.py --exploration     # 100k-step exploration ablations -> results/ablations/exploration/
python analysis/analyze_extension.py      # bootstrapping, ensemble size, capacity, ensemble TS (section 4 of its output)
python analysis/exploration_ablation.py   # committee-as-ensemble, rule A vs B inside the ensemble, ensemble TS
```

| Ablation | Agents | Run |
|---|---|---|
| Bootstrapping hurts | `boot_avg` vs `boot_avg_p1`; `boot_avg_m5` vs `boot_avg_m5_p1` | `--long` |
| Five members | `boot_avg_m5_p1` vs `boot_avg`, `boot_avg_p1`, `nb1_h100_lr1` | `--long` |
| Not just capacity | `nb1_h1000_lr{0.01,0.1,1}`, fan-in scaled `nb1s_h1000_lr{0.1,1}`, `nb1s_h100_lr1` | `--long` |
| Ensemble Thompson sampling | `boot_ts` vs `nb1_h100_lr1` (seed 100; and seeds 0–4 at 100k) | `--long`, `--exploration` |
| NB2's committee as an ensemble | `comm_ucb_E_b0.0` vs `nb2`, seed 0, 100k | `--exploration` |
| Update rule inside the ensemble | `comm_ts_A` vs `comm_ts_E`; `comm_ucb_A_b1.0` vs `comm_ucb_E_b1.0`; `comm_ucb_A_b2.0` | `--exploration` |

In `EnsembleBandit`, rule `'E'` is Rule C (train on every play, step lr).

## Part 4: Statlog (Shuttle) transfer (Section 5.4)

The transfer package runs every agent with the Cover Type hyperparameters unchanged.
Shuttle rows are shuffled once with seed 42 and replayed for 500k steps. Under drift,
labels rotate every 100k steps. Mistakes, rather than Cover Type's 0.93 regret reference,
are reported.

```bash
cd shuttle_transfer
python run_shuttle.py                         # 11 agents x 10 seeds x 2 settings
python run_shuttle.py --agents nb2 ensce_g0.005_lr1 --seeds 0 1 --horizon 20000
python summarize_shuttle.py
python recovery_stats.py results/shuttle/drift --every 100000 --threshold 0.95 0.90
```

Saved rewards are under `shuttle_transfer/results/shuttle/{stationary,drift}/`, and the
summaries are rebuilt by `summarize_shuttle.py`.

## Map from the paper to the code

| Paper | Run | Analysis | Results |
|---|---|---|---|
| Table 2 (stationary reproduction) | `run_reproduction.py --stationary` | `analysis/aggregate.py` | `results/stationary/` |
| Single-model claims (82.7%, Section 3.6) | `run_reproduction.py --singles` | `analysis/update_rule_table.py` | `results/single_models/` |
| Table 4 and the five drift claims | `run_reproduction.py --drift` | `analysis/aggregate_drift.py` | `results/drift/` |
| Table 3 (update rules) | `run_update_rules.py` (+ `--singles`) | `analysis/update_rule_table.py`, `analysis/compare_rules.py` | `results/update_rules/` |
| Gap B diagnosis (Section 4) | `diagnose_drift.py 7 6` | (prints) | – |
| Table 5 (stationary extension) | `run_extension.py --tune --tune-neural --stationary` | `analysis/analyze_extension.py` | `results/extension/`, `results/tuning/` |
| Early horizons (Section 5.2) | (saved runs) | `analysis/early_regret.py` | – |
| Table 6 (drift extension) | `run_extension.py --drift` | `analysis/aggregate_drift.py`, `analysis/analyze_drift.py` | `results/drift/` |
| "Both ingredients are necessary" (5.3) | `run_extension.py --drift-pilot` | `analysis/analyze_drift.py` | `results/drift_pilot/` |
| Section 6 ablations | `run_ablations.py --long --exploration` | `analysis/analyze_extension.py`, `analysis/exploration_ablation.py` | `results/ablations/` |
| Shuttle transfer (5.4) | `cd shuttle_transfer && python run_shuttle.py` | `summarize_shuttle.py`, `recovery_stats.py` | `shuttle_transfer/results/shuttle/` |

## Rebuilding the tables from the saved results

All result files are included, so these commands rebuild every table in a few minutes without
running any agent:

```bash
python analysis/aggregate.py
python analysis/aggregate_drift.py
python analysis/update_rule_table.py
python analysis/compare_rules.py
python analysis/analyze_extension.py
python analysis/analyze_drift.py
python analysis/early_regret.py
python analysis/exploration_ablation.py
```

All tables report mean ± sample standard deviation (ddof = 1) over the ten seeds.

## Checking reproducibility

```bash
python tests/check_reproducibility.py          # about 3-4 min
python tests/check_reproducibility.py --full   # about 15 min
```

This reruns short prefixes of stored runs with the current code and checks that they match step
for step. It covers one run of every agent family: baselines, NB1/NB2/NB3 under each update rule,
NeuralBandit++, the ensembles, Neural UCB/TS, and the ablation agents. Some runs cross a drift
rotation. Runs are deterministic per seed, and the first n steps of a run do not depend on
its length.

## Repository structure

```
.
├── README.md
├── requirements.txt
├── prepare_data.py              # download, encode and shuffle Cover Type -> data/
├── run_reproduction.py          # Part 1: Tables 2 and 4
├── run_update_rules.py          # Part 1: Table 3
├── run_extension.py             # Part 2: tuning, Tables 5 and 6, drift pilot
├── run_ablations.py             # Part 3: Section 6
├── diagnose_drift.py            # Gap B: dead arms under drift
├── neuralbandit/
│   ├── bandit.py                # Random, Banditron, LinUCB, CTS, NB1, NB2, NB3 (rule A) and run()
│   ├── update_rules.py          # NB1/NB2/NB3 under Rules B and C
│   ├── committee.py             # scores all ensemble members in one pass (shared weight views)
│   ├── ensemble.py              # EnsembleBandit: NeuralBandit++ and ensemble ablations
│   ├── ce_loss.py               # NB1 with cross-entropy
│   ├── neural_ucb.py            # Neural UCB and Neural TS (diagonal Z)
│   ├── scaled_init.py           # NB1 with fan-in scaled initial weights
│   ├── agents.py                # make_agent(name, seed): every agent by name
│   └── runner.py                # parallel runner, atomic saves, shared constants
├── analysis/
│   ├── metrics.py               # regret reference, recovery-time definition
│   ├── aggregate.py             # Table 2 + figure
│   ├── aggregate_drift.py       # Tables 4 and 6 + figure
│   ├── update_rule_table.py     # Table 3
│   ├── compare_rules.py         # capped Rule B vs Rule A, per seed
│   ├── analyze_extension.py     # Table 5, tuning grids, seed-100 ablations
│   ├── analyze_drift.py         # drift segments, pilot, paired comparisons
│   ├── early_regret.py          # short-horizon regret
│   └── exploration_ablation.py  # 100k-step exploration ablations
├── tests/
│   └── check_reproducibility.py # replays stored runs and compares step for step
├── data/                        # X.npy, y.npy, columns.json, bin_edges.json
├── results/
│   ├── stationary/              # reproduction, rule A, seeds 0-9 (+ table and figure)
│   ├── drift/                   # reproduction and extension agents with drift, seeds 0-9
│   ├── single_models/           # 15 NB1 models, rule A, seed 0
│   ├── update_rules/            # <stationary|drift>_rule<B|C>/, singles_rule<C>/, tables
│   ├── extension/               # extension agents, stationary, seeds 0-9
│   ├── tuning/                  # seed-100 grids (500k steps)
│   ├── drift_pilot/             # seed-100 drift pilot
│   └── ablations/               # seed-100 ablations (2.5M) and exploration/ (100k)
└── shuttle_transfer/
    ├── prepare_shuttle.py       # download and encode Shuttle
    ├── run_shuttle.py           # stationary and drift transfer runs
    ├── summarize_shuttle.py     # mistakes and paired comparisons
    ├── recovery_stats.py        # drift recovery analysis
    ├── data/                    # prepared Shuttle arrays
    └── results/shuttle/         # saved Shuttle reward arrays and summaries
```

## Agent names

Result files are named `<agent>_seed<k>.npy`. `neuralbandit/agents.py` documents every name.
The main ones:

| Name | Paper | Agent |
|---|---|---|
| `nb2`, `nb3` | NB2, NB3 | committees of 15 NB1 models, EXP3 selection |
| `ensce_g0.005_lr1` | **Ens-CE / NeuralBandit++** | 10 × (100 hidden, lr 1), averaged, cross-entropy, γ = 0.005, Rule C |
| `boot_avg_p1` | Ens-SE | same ensemble, squared error, γ = 0 |
| `boot_avg_p1_g0.005` | Ens-SE + γ = 0.005 | |
| `boot_avg` | Ensemble, bootstrapped (p = 0.8) | each member trains on a step with probability 0.8 |
| `nb1g0_h100_lr1` | Single NB1 (γ = 0) | identical to Neural UCB with ν = 0 |
| `nb1_h100_lr1` | Single NB1 (γ = 0.005) | |
| `nb1ce_g0_lr0.1` | Single NB1, cross-entropy (lr 0.1) | |
| `nucb_nu0.01_lam1.0`, `nts_nu0.01_lam0.1` | Neural UCB, Neural TS | one 100-unit network per action, diagonal Z, online SGD |

## Not included

- The NB3 EXP3 inspection in Section 3.6 (largest per-action EXP3 probabilities, classes never
  predicted) and the synthetic saturation check in Section 4 (a network at output 4×10⁻⁶ under
  200 consecutive wins) were run interactively during development and are not scripted here.
- The baseline tuning grid outputs (Section 3.2) were recorded only as printed numbers;
  `run_reproduction.py --tune-baselines` regenerates them.

## Citation of the reproduced paper

```bibtex
@inproceedings{allesiardo2014neural,
  title     = {A Neural Networks Committee for the Contextual Bandit Problem},
  author    = {Allesiardo, Robin and F{\'e}raud, Rapha{\"e}l and Bouneffouf, Djallel},
  booktitle = {Neural Information Processing (ICONIP 2014)},
  series    = {Lecture Notes in Computer Science},
  volume    = {8834},
  pages     = {374--381},
  publisher = {Springer},
  year      = {2014}
}
```
