"""
Hyperparameter sweep driver — Figure-1 style (1×2 layout: stochastic | switching).

Both EXP3 (bandit_grid) and FPOP (fpop_grid) consume the SAME shared per-(s,a)
reward stream per seed (mirrors `compare_exp3_fpop.py`). Comparator is the
*best-fixed-path-in-hindsight* on the realised stream — same as
`compare_exp3_fpop.py` — so EXP3 and FPOP regret magnitudes are directly
comparable.

Panels:
  - Left  : stationary Bernoulli rewards (μ = 0.5 ± gap/2 on opt vs non-opt)
  - Right : Tsallis-INF §8 mode-switching Bernoulli rewards. Schedule =
            200 × 1.6 doubling. The OPT (s,a) advantage *flips sign* across
            modes (mode 0: opt is best; mode 1: anti-opt is best), so
            switching genuinely degrades both algorithms — FPOP can no
            longer just lock onto OPT via its full-info advantage. Best
            fixed path in hindsight stays well-defined and ≥ algo's
            cumulative reward (slip = 0 → no slip-induced negative dips).

Default gap/delta = 0.01 (small): noise dominates, both algorithms produce
comparable Õ(√T) curves matching `compare_exp3_fpop.py` weak regime.

Usage:
    python3 sweep_hyperparams.py                # run all sweeps
    python3 sweep_hyperparams.py --only eta     # only eta sweeps
    python3 sweep_hyperparams.py --only gamma beta
"""

import os
import sys
import time
import math
import argparse

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bandit_grid import run as run_bandit, edge_list
from fpop_grid   import run_fpop, OPT, SA


HERE       = os.path.dirname(os.path.abspath(__file__))
BANDIT_DIR = os.path.join(HERE, "figures", "bandit")
FPOP_DIR   = os.path.join(HERE, "figures", "fpop")

BANDIT_BASE = dict(T=5000, delta=0.01, gamma=0.077, eta=0.007, beta=0.007)
FPOP_BASE   = dict(T=5000, eta=0.08, delta=0.05, slip=0.0, gap=0.01,
                   reward_type="adversarial")
COLORS      = ["#e74c3c", "#3498db", "#2ecc71", "#9b59b6"]


# ---- Edge ↔ (s,a) bijection (mirrors compare_exp3_fpop.py) -----------------
def _edge_to_sa(edge):
    (r, c), (rp, cp) = edge
    return ((r, c), 0 if cp == c + 1 else 1)

SA_ORDER = [_edge_to_sa(e) for e in edge_list]
N_SA     = len(SA_ORDER)
# Per-(s,a) indicator: True if action matches OPT policy. Used to bias the
# stream μ on opt-policy (s,a).
OPT_MASK = np.array([OPT.get(s) == a for (s, a) in SA_ORDER])
assert N_SA == len(SA), "edge ↔ (s,a) bijection broken"


def stochastic_stream(seed, T, gap):
    """Stationary Bernoulli rewards, μ = 0.5 ± gap/2 on opt vs non-opt."""
    rng = np.random.default_rng(seed)
    mu  = np.where(OPT_MASK, 0.5 + gap / 2, 0.5 - gap / 2)
    return (rng.random((T, N_SA)) < mu).astype(float)


def switching_stream(seed, T, gap):
    """Tsallis-INF §8 mode-switching with **flipping** opt — schedule
    200 × 1.6. Mode 0: opt μ = 0.5 + gap/2 (opt better). Mode 1: opt
    μ = 0.5 − gap/2 (opt worse, anti-opt better). Forces both EXP3 and
    FPOP to re-learn after every switch — FPOP can no longer lock onto
    OPT and trivially zero its regret. Best-fixed-path in hindsight is
    well-defined per realisation and ≥ algorithm's cumulative reward."""
    rng = np.random.default_rng(seed + 99_991)
    rewards = np.zeros((T, N_SA), dtype=float)
    sw_dur = 200; sw_at = sw_dur; mode = 0
    for t in range(T):
        if (t + 1) > sw_at:
            mode  = 1 - mode
            sw_dur = int(math.ceil(sw_dur * 1.6))
            sw_at += sw_dur
        if mode == 0:
            mu = np.where(OPT_MASK, 0.5 + gap / 2, 0.5 - gap / 2)
        else:
            mu = np.where(OPT_MASK, 0.5 - gap / 2, 0.5 + gap / 2)
        rewards[t] = (rng.random(N_SA) < mu).astype(float)
    return rewards


# (algo, param, values, labels, seeds, outdir, outfile)
# Algorithm hyperparameters only — env-gap (bandit δ / fpop gap) is swept
# separately by compare_gap_sweep.py since it's an environment property.
# Bandit: η, γ, β.
# FPOP:   η, δ, slip.
SWEEPS = [
    ("bandit", "eta",   [0.001, 0.007, 0.05, 0.15],
        ["η=0.001 (too small)", "η=0.007 (theory ✓)",
         "η=0.05 (too large)", "η=0.15 (very large)"],
        20, BANDIT_DIR, "bandit_eta_sweep.png"),
    ("bandit", "gamma", [0.01, 0.077, 0.20, 0.50],
        ["γ=0.01 (low)", "γ=0.077 (theory ✓)",
         "γ=0.20 (high)", "γ=0.50 (very high)"],
        20, BANDIT_DIR, "bandit_gamma_sweep.png"),
    ("bandit", "beta",  [0.001, 0.007, 0.05, 0.20],
        ["β=0.001 (low)", "β=0.007 (theory ✓)",
         "β=0.05 (high)", "β=0.20 (very high)"],
        20, BANDIT_DIR, "bandit_beta_sweep.png"),
    ("fpop",   "eta",   [0.02, 0.08, 0.20, 0.50],
        ["η=0.02 (small)", "η=0.08 (default)",
         "η=0.20 (large)", "η=0.50 (very large)"],
        10, FPOP_DIR,   "fpop_eta_sweep.png"),
    ("fpop",   "delta", [0.005, 0.05, 0.20, 0.50],
        ["δ=0.005", "δ=0.05 (default)", "δ=0.20", "δ=0.50"],
        10, FPOP_DIR,   "fpop_delta_sweep.png"),
    ("fpop",   "slip",  [0.0, 0.05, 0.15, 0.30],
        ["slip=0.0 (default)", "slip=0.05",
         "slip=0.15", "slip=0.30"],
        10, FPOP_DIR,   "fpop_slip_sweep.png"),
]


def avg_curve(algo, param, value, switching, seeds, T):
    """Build the shared stream once per seed; feed to both algos.
    Comparator is best-fixed-path-in-hindsight on the realised stream
    (mirrors compare_exp3_fpop.py) — directly comparable between EXP3 and
    FPOP and ≥ 0 with slip = 0 (slip > 0 in fpop_grid can introduce small
    transient negatives but the small gap = 0.01 keeps these negligible)."""
    base        = BANDIT_BASE if algo == "bandit" else FPOP_BASE
    env_gap_key = "delta" if algo == "bandit" else "gap"
    env_gap     = value if param == env_gap_key else base[env_gap_key]
    make_stream = switching_stream if switching else stochastic_stream

    curves = []
    for s in range(seeds):
        rewards = make_stream(s, T, env_gap)
        if algo == "bandit":
            kw = {**BANDIT_BASE, "T": T, param: value, "seed": s,
                  "reward_stream": rewards}
            curves.append(run_bandit(**kw))
        else:
            kw = {**FPOP_BASE, "T": T, param: value, "seed": s,
                  "reward_stream": rewards,
                  "sa_order": SA_ORDER,
                  "reward_type": "adversarial"}
            curves.append(run_fpop(**kw))
    arr = np.stack(curves)
    return arr.mean(0), arr.std(0)


def make_figure(algo, param, values, labels, seeds, outdir, outfile):
    T = (BANDIT_BASE if algo == "bandit" else FPOP_BASE)["T"]
    x = np.arange(1, T + 1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
    titles = ["Fixed stochastic env (Bernoulli)",
              "Switching adversarial env (Tsallis-INF §8)"]

    for ax, switching, title in zip(axes, [False, True], titles):
        for v, lbl, c in zip(values, labels, COLORS):
            m, s = avg_curve(algo, param, v, switching, seeds, T)
            ax.plot(x, m, color=c, lw=1.6, label=lbl)
            ax.fill_between(x, m - s, m + s, color=c, alpha=0.15)
        ax.axhline(0, color="k", lw=0.5, ls=":")
        ax.set_xlabel("t")
        ax.set_ylabel("Pseudo-regret")
        ax.set_title(title)
        ax.legend(loc="upper left", fontsize=8)
        ax.grid(alpha=0.3)

    fig.suptitle(f"{algo.upper()}: effect of {param} on regret "
                 "(other params fixed, shared reward stream per seed)",
                 fontweight="bold")
    fig.tight_layout()

    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, outfile)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--only", nargs="*", default=None,
                   help="Run only sweeps whose param matches "
                        "(e.g. --only eta gamma).")
    args = p.parse_args()

    for sweep in SWEEPS:
        algo, param = sweep[0], sweep[1]
        if args.only and param not in args.only:
            continue
        t0 = time.time()
        path = make_figure(*sweep)
        dt = time.time() - t0
        print(f"[{dt:6.1f}s] wrote {path}")
