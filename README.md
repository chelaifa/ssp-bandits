# Shortest-Path Problems via Combinatorial Bandits and MDPs

**EPFL Master's Semester Project — Spring 2026**  
Student: Youssef Chelaifa | Supervisors: Prof. Daniel Kuhn, Mengmeng Li

This repository contains the code and LaTeX source for the project report, which studies when shortest-path problems are best modeled as combinatorial bandits (EXP3) versus reinforcement learning / MDPs (FPOP), across several graph topologies and adversary types.

---

## Results

Across the four topologies (parallel, grid, bottleneck, shuffled), the two algorithms split the regime cleanly:

- **Adversarial reward streams (EMA leader-punishing adversary, switching environments):** EXP3 outperforms FPOP. Its combinatorial-bandit view sidesteps the stationarity assumption baked into FPOP's optimistic DP, and its policy regret stays sublinear where FPOP's grows.
- **Stochastic settings with a sufficient suboptimality gap Δ:** FPOP wins. Its gap-dependent exploration cost O(|S||A| log T / Δ) beats EXP3's √T scaling once Δ is large enough to distinguish arms — the threshold is visible in the gap sweeps under `*/figures/gap_sweep.png`.

See `main.tex` for the full analysis.

---

## Repository structure

```
.
├── main.tex              # Full project report (LaTeX source)
├── names.bib             # Bibliography
├── parallel/             # Experiments on K disjoint parallel paths
├── grid/                 # Experiments on K×K grid DAG
├── bottleneck/           # Experiments on W-decision bottleneck DAG
├── shuffled/             # Experiments on shuffled (mixed-overlap) DAG
├── comparisons/          # Cross-topology summary figures
├── papers/               # Reference PDFs
└── docs/                 # Additional notes / derivations
```

---

## `parallel/` — file-by-file

The parallel topology has K disjoint paths of length L (source → K intermediate chains → sink). It is FPOP's strongest setting (one real MDP decision) and EXP3's weakest (no edge sharing across paths).

| File | Role |
|------|------|
| `bandit_parallel.py` | Core EXP3 implementation. `mode="path"` runs standard K-armed bandit on path losses (canonical for disjoint paths); `mode="edge"` runs the György et al. edge-level semi-bandit. Also exposes `run_with_history` and `run_with_snapshots` for diagnostic runs. |
| `fpop_parallel.py` | Core FPOP implementation as a layered SSP. Includes the optimistic DP (`optimistic_dp_loss`), the L1-ball shift (`_shift_min`), FPL perturbations, and epoch doubling. Exposes `run_fpop`, `run_with_history`, and `run_with_snapshots`. |
| `bandit_parallel_adv.py` | Thin wrapper around `bandit_parallel.py` adding `reward_stream` support for the adaptive EMA adversary. Only `mode="path"` is supported under the adversary. |
| `fpop_parallel_adv.py` | Thin wrapper around `fpop_parallel.py` adding `reward_stream` and `sa_order` support for the adaptive EMA adversary. |
| `compare_parallel.py` | Head-to-head EXP3 vs FPOP on the stationary stochastic setting (Bernoulli and Uniform streams, weak and strong gap). Produces `figures/compare_parallel.png`. |
| `compare_best.py` | EXP3 vs FPOP at their best-per-regime hyperparameters, in stationary and Tsallis-INF §8 switching environments. Produces `figures/compare_best.png`. |
| `compare_gap_sweep.py` | Sweeps the suboptimality gap Δ continuously (Bernoulli, Uniform, and switching streams) to locate the threshold where FPOP pulls ahead. Produces `figures/gap_sweep.png`. |
| `compare_policy_regret.py` | EXP3 vs FPOP under the leader-punishing EMA adversary, scored by policy regret on each algorithm's realized emitted stream. Sweeps α ∈ {0, 0.1, 0.25, 0.5, 1.0}. Produces `figures/policy_regret_sweep.png`. |
| `compare_policy_regret_eta_sweep.py` | FPOP η ablation under the EMA adversary (η × α grid), with EXP3 overlaid as reference. Produces `figures/policy_regret_eta_sweep.png`. |
| `compare_policy_regret_delta_sweep.py` | FPOP conf_delta ablation under the EMA adversary (conf_δ × α grid). Produces `figures/policy_regret_delta_sweep.png`. |
| `sweep_hyperparams.py` | Single driver for hyperparameter sweeps (η, γ for EXP3; η, conf_delta, slip for FPOP) in both stationary and switching environments. Results inform the "best params" used in `compare_best.py`. |

---

## Running the experiments

All scripts are self-contained and write figures to a `figures/` subdirectory alongside the script. Run from the repo root or from inside the relevant topology folder:

```bash
# Example: stationary head-to-head on parallel paths
python3 parallel/compare_parallel.py

# Example: policy-regret sweep (EMA adversary)
python3 parallel/compare_policy_regret.py

# Example: hyperparameter sweep (all knobs)
python3 parallel/sweep_hyperparams.py
```

Dependencies: `numpy`, `matplotlib`. No other packages required.

---

## Algorithms

**EXP3** (Algorithm 1 in the report): path-softmax semi-bandit with shifted inverse-propensity-weighted edge gains, mixing parameter γ, step size η, and bias term β. Adversarial guarantee: E[R_T] = O(√(LET log P)).

**FPOP** (Algorithm 2 in the report): Follow-the-Perturbed-Optimistic-Policy on a layered SSP. Combines L1-confidence-ball optimism over unknown transitions with FPL exponential perturbations and epoch doubling. Stochastic guarantee: E[R_T] = Õ(L|S||A|√T); gap-dependent exploration cost O(|S||A| log T / Δ).

See `main.tex` (Sections 1–3) for full algorithm descriptions, proofs, and topology-by-topology analysis.
