"""
Hyperparameter sweep driver for the bottleneck-paths example — port of
[grid/sweep_hyperparams.py](../grid/sweep_hyperparams.py). Single driver,
SWEEPS table, 1×2 panels per figure (stationary Bernoulli | Tsallis-INF
§8 mode-switching).

Structural notes vs the grid driver:
  - EXP3 here is **edge-mode** ([bandit_bottleneck.run_bandit](bandit_bottleneck.py)) —
    the only mode on bottleneck and the paper-aligned György et al.
    estimator (1 − ℓ + β)/q. All three knobs (η, γ, β) are exposed via
    the `hypers` dict.
  - FPOP exposes η, conf_delta (the confidence parameter for the
    transition-radius `ld` term), and slip. We sweep all three.
  - Loss streams of shape `(T, E=4W)` go in via `losses_stream=` for
    EXP3 and FPOP — both consume losses in the same edge order (the
    SA↔edge bijection on bottleneck is 1-to-1, see
    [compare_policy_regret.py:36-47](compare_policy_regret.py#L36)).

Both algorithms see the SAME shared per-edge loss stream per seed, so
EXP3/FPOP magnitudes are directly comparable.

Usage:
    python3 sweep_hyperparams.py                # run all sweeps
    python3 sweep_hyperparams.py --only eta     # only eta sweeps
    python3 sweep_hyperparams.py --only conf_delta slip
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
from bandit_bottleneck import run_bandit, make_problem, default_hypers
from fpop_bottleneck   import run_fpop, build_ssp


HERE       = os.path.dirname(os.path.abspath(__file__))
BANDIT_DIR = os.path.join(HERE, "figures", "bandit")
FPOP_DIR   = os.path.join(HERE, "figures", "fpop")

W          = 4
T_DEFAULT  = 5000
GAP        = 0.01    # tiny env-gap so noise dominates (matches grid driver)

# Bandit edge-mode: η, γ, β are real knobs (default_hypers gives 0.015/0.10/0.007).
BANDIT_BASE = dict(W=W, T=T_DEFAULT)
# FPOP: explicit eta=0.08 baseline so the eta sweep row is comparable to
# grid's at η=0.08. conf_delta=0.05 is the (now-exposed) default.
FPOP_BASE   = dict(W=W, T=T_DEFAULT, slip=0.0,
                   eta=0.08, conf_delta=0.05)

COLORS      = ["#e74c3c", "#3498db", "#2ecc71", "#9b59b6"]


# ---------------------------------------------------------------------------
# Edge layout: column e in (T, E) loss stream matches both bandit's edge
# indexing and FPOP's SA indexing (1-to-1 bijection on bottleneck).
# Optimal path = path 0 (first fan-out + first fan-in).
# ---------------------------------------------------------------------------
PROB     = make_problem(W)
N_EDGES  = PROB['E']            # 4W = 16
OPT_MASK = PROB['M'][0].astype(bool)
assert OPT_MASK.sum() == 4
SSP      = build_ssp(W)
assert len(SSP['SA']) == N_EDGES


def stochastic_stream(seed, T, gap):
    """Stationary Bernoulli losses, μ_loss = 0.5 - gap/2 on opt edges
    (lower loss = better) and 0.5 + gap/2 elsewhere."""
    rng = np.random.default_rng(seed)
    mu_loss = np.where(OPT_MASK, 0.5 - gap / 2, 0.5 + gap / 2)
    return (rng.random((T, N_EDGES)) < mu_loss).astype(float)


def switching_stream(seed, T, gap):
    """Tsallis-INF §8 mode-switching with FLIPPING opt — schedule
    200 × 1.6. Mode 0: opt loss-mean = 0.5 − gap/2 (opt better).
    Mode 1: opt loss-mean = 0.5 + gap/2 (opt worse, anti-opt better)."""
    rng = np.random.default_rng(seed + 99_991)
    losses = np.zeros((T, N_EDGES), dtype=float)
    sw_dur = 200; sw_at = sw_dur; mode = 0
    for t in range(T):
        if (t + 1) > sw_at:
            mode  = 1 - mode
            sw_dur = int(math.ceil(sw_dur * 1.6))
            sw_at += sw_dur
        if mode == 0:
            mu = np.where(OPT_MASK, 0.5 - gap / 2, 0.5 + gap / 2)
        else:
            mu = np.where(OPT_MASK, 0.5 + gap / 2, 0.5 - gap / 2)
        losses[t] = (rng.random(N_EDGES) < mu).astype(float)
    return losses


# (algo, param, values, labels, seeds, outdir, outfile)
# Bandit edge-mode: η, γ, β. FPOP: η, conf_delta, slip.
SWEEPS = [
    ("bandit", "eta",   [0.001, 0.007, 0.05, 0.20],
        ["η=0.001 (very small)", "η=0.007 (small)",
         "η=0.05 (moderate)", "η=0.20 (large)"],
        20, BANDIT_DIR, "bandit_eta_sweep.png"),
    ("bandit", "gamma", [0.01, 0.077, 0.20, 0.50],
        ["γ=0.01 (low)", "γ=0.077", "γ=0.20 (high)", "γ=0.50 (very high)"],
        20, BANDIT_DIR, "bandit_gamma_sweep.png"),
    ("bandit", "beta",  [0.001, 0.007, 0.05, 0.20],
        ["β=0.001 (very small)", "β=0.007 (default)",
         "β=0.05 (moderate)", "β=0.20 (large)"],
        20, BANDIT_DIR, "bandit_beta_sweep.png"),
    ("fpop",   "eta",   [0.02, 0.08, 0.20, 0.50],
        ["η=0.02 (small)", "η=0.08 (default)",
         "η=0.20 (large)", "η=0.50 (very large)"],
        10, FPOP_DIR,   "fpop_eta_sweep.png"),
    ("fpop",   "conf_delta", [0.005, 0.05, 0.20, 0.50],
        ["conf_δ=0.005", "conf_δ=0.05 (default)",
         "conf_δ=0.20", "conf_δ=0.50"],
        10, FPOP_DIR,   "fpop_conf_delta_sweep.png"),
    ("fpop",   "slip",  [0.0, 0.05, 0.15, 0.30],
        ["slip=0.0 (default)", "slip=0.05",
         "slip=0.15", "slip=0.30"],
        10, FPOP_DIR,   "fpop_slip_sweep.png"),
]


def _run_bandit_with_param(param, value, loss_stream, seed, T):
    """Call run_bandit with the bandit `hypers` dict updated for the
    sweep param. Other hypers come from default_hypers."""
    hyp = dict(default_hypers(W, T))
    hyp[param] = value
    r, _ = run_bandit(W=W, T=T, seed=seed, hypers=hyp,
                      losses_stream=loss_stream)
    return r


def _run_fpop_with_param(param, value, loss_stream, seed, T):
    kw = {**FPOP_BASE, "T": T, "seed": seed, param: value,
          "losses_stream": loss_stream}
    return run_fpop(**kw)


def avg_curve(algo, param, value, switching, seeds, T):
    """Build the shared loss stream once per seed and feed it to the
    runner under sweep. Comparator (best-fixed-path-in-hindsight on the
    realised stream) is built into both run_bandit and run_fpop, so the
    returned regret arrays are directly stack-averageable."""
    make_stream = switching_stream if switching else stochastic_stream
    runner = _run_bandit_with_param if algo == "bandit" else _run_fpop_with_param

    curves = []
    for s in range(seeds):
        loss_stream = make_stream(s, T, GAP)
        curves.append(runner(param, value, loss_stream, s, T))
    arr = np.stack(curves)
    return arr.mean(0), arr.std(0)


def make_figure(algo, param, values, labels, seeds, outdir, outfile):
    T = T_DEFAULT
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
        ax.set_ylabel("Cumulative regret")
        ax.set_title(title)
        ax.legend(loc="upper left", fontsize=8)
        ax.grid(alpha=0.3)

    fig.suptitle(f"{algo.upper()} on bottleneck (W={W}): "
                 f"effect of {param} on regret "
                 "(other params fixed, shared loss stream per seed)",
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
