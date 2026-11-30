# EvoBO: Enabling Evolving Design Spaces for Human-in-the-loop Bayesian Optimization

Supplementary code and data for anonymous review.

This repository contains:

1. **Method implementation** (`evobo/`) — Bayesian optimization with dynamic design spaces via kernel-based marginalization.
2. **Technical evaluation** (`evaluation/`) — Three simulation studies comparing our method against baselines.
3. **User study** (`user_study/`) — Analysis and data from a controlled experiment with 16 participants.
4. **Unit tests** (`tests/`) — Tests for the core marginalization behaviour.

## Requirements

- Python >= 3.13
- [uv](https://docs.astral.sh/uv/) (Python package manager)
- Tested on MacOS, M3. The shell scripts should work on ubuntu, but not windows. 

## Setup

```sh
uv sync
```

## Reproduce Results

### Re-run technical evaluation (optional)

Pre-computed results are included (`raw*.pkl`, `processed*.csv`). To re-run from scratch:

```sh
cd evaluation
bash run_studies.sh --seq    # sequential; drop --seq for parallel via tmux
```

This runs all three studies. Each study checkpoints progress, so interrupted runs resume. However, this will take a while to run. 

### Statistical analysis

```sh
cd evaluation
bash analyse_studies.sh
```

Outputs are written to `analysis_*.txt` in each study folder.

### Generate paper figures

```sh
# Technical evaluation (Fig. 5, 6, 7)
cd evaluation
bash plot_studies.sh

# User study (Fig. 9, 10)
cd ..
uv run user_study/analyze.py
```

Generated figures:

| Paper | File | Description |
|-------|------|-------------|
| Fig. 5 | `evaluation/figures/figure5.pdf` | Local regret over iterations (addition, Study 1) |
| Fig. 6 | `evaluation/figures/figure6.pdf` | GP posterior slice: Ours vs Impute |
| Fig. 7 | `evaluation/figures/figure7.pdf` | Local regret bar charts (Studies 2 & 3) |
| Fig. 9 | `user_study/figures/figure9.pdf` | User study boxplots |
| Fig. 10 | `user_study/figures/figure10.pdf` | Best-so-far within phase |

## Repository Structure

```
.
├── evobo/                       # Core method implementation
│   ├── types.py                 #   Parameter, Observation, DesignSpace
│   ├── kernel.py                #   RBF kernel + marginalization integrals
│   ├── surrogate.py             #   Gaussian process surrogate
│   ├── optimizer.py             #   BayesianOptimizer (ask/tell/add/remove/freeze)
│   ├── utils.py                 #   Normalization, Cholesky, config loading
│   └── bt.py                    #   Bradley-Terry model
├── config/                      # Configuration files
│   ├── hyperparameters.yaml     #   GP hyperparameter bounds
│   ├── optimizer.yaml           #   Acquisition function settings
│   └── benchmark.yaml           #   Benchmark objective specification
├── evaluation/                  # Technical evaluation (Sec. 6)
│   ├── benchmark.py             #   Synthetic objective function
│   ├── runners.py               #   Trial execution infrastructure
│   ├── plotting.py              #   Shared plotting utilities
│   ├── utils.py                 #   Shared analysis utilities
│   ├── plot_studies_2_3.py      #   Fig. 7
│   ├── study_1/                 #   Study 1: Edit timing
│   │   ├── run.py               #     Data generation
│   │   ├── analysis.py          #     Statistical analysis
│   │   └── plot.py              #     Fig. 5, Fig. 6
│   ├── study_2/                 #   Study 2: Edit magnitude
│   │   ├── run.py
│   │   └── analysis.py
│   └── study_3/                 #   Study 3: Edit frequency
│       ├── run.py
│       └── analysis.py
├── user_study/                  # User study (Sec. 7)
│   ├── analyze.py               #   Fig. 9, Fig. 10
│   └── data/                    #   Session data (P01–P16)
├── tests/                       # Unit tests
├── pyproject.toml
└── README.md
```
