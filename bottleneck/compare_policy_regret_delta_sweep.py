"""
compare_policy_regret_delta_sweep.py — FPOP conf_delta ablation under
the leader-punishing EMA adversary on the bottleneck DAG (W=4).

Companion to [compare_policy_regret_eta_sweep.py](compare_policy_regret_eta_sweep.py).
Same adversary, comparator, α grid, T/seeds, η fixed at 0.08. The single
difference: we sweep FPOP's conf_delta (the confidence parameter feeding
the optimism radius `ld`) and lay out the result as a (conf_δ × α) grid.

Mirrors [grid/compare_policy_regret_delta_sweep.py](../grid/compare_policy_regret_delta_sweep.py)
and [parallel/compare_policy_regret_delta_sweep.py](../parallel/compare_policy_regret_delta_sweep.py).

Outputs the figure to bottleneck/figures/policy_regret_delta_sweep.png.
"""
import sys, os, time
import numpy as np

_here = os.path.dirname(os.path.abspath(__file__))
_root = os.path.dirname(_here)
sys.path.insert(0, os.path.join(_root, "grid"))
sys.path.insert(0, _here)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from bandit_bottleneck_adv import run_bandit
from fpop_bottleneck_adv   import run_fpop
from bandit_bottleneck     import make_problem
from fpop_bottleneck       import build_ssp
from adv_adversary         import AdaptiveAdversary
from policy_regret         import (RecordingAdversary,
                                   reconstruct_cum_alg_loss,
                                   realized_min_path_loss)


# ---------------------------------------------------------------------------
T          = 10000
SEEDS      = 8
W          = 4
ETA_FPOP   = 0.08
ETA_ADV    = 0.01
ALPHAS     = [0.0, 0.1, 0.25, 0.5, 1.0]
CONF_DELTAS_FPOP = [0.001, 0.01, 0.05, 0.2, 0.5]

V_FIXED = 1.0 / 12.0
C_BERN  = 2.0 * np.sqrt(V_FIXED)

COL_EXP3 = "#c0392b"
COL_FPOP = "#1f6391"

BANDIT_HYP = dict(eta=0.015, gamma=0.10, beta=0.007)


# ---------------------------------------------------------------------------
def build_M_sa(W):
    prob = make_problem(W)
    ssp  = build_ssp(W)
    edge_list = prob['edge_list']
    SA = ssp['SA']
    assert len(edge_list) == len(SA)
    for i, ((s, a), (u, v)) in enumerate(zip(SA, edge_list)):
        tgt = ssp['succ'](s, a)
        assert (s, tgt) == (u, v), f"W={W} bijection mismatch at {i}"
    return prob['M'].astype(float), list(SA)


M_SA, SA_ORDER = build_M_sa(W)
N_SA = M_SA.shape[1]
P    = M_SA.shape[0]


def base_bernoulli_stream(seed):
    rng = np.random.default_rng(seed)
    bern01 = (rng.random((T, N_SA)) < 0.5).astype(float)
    return 0.5 + (bern01 - 0.5) * C_BERN


def run_seed(seed, alpha):
    base = base_bernoulli_stream(seed)

    rec_e = RecordingAdversary(AdaptiveAdversary(base, alpha=alpha,
                                                  eta_adv=ETA_ADV), T=T)
    run_bandit(W=W, T=T, seed=seed, hypers=BANDIT_HYP, reward_stream=rec_e)
    cum_e = reconstruct_cum_alg_loss(rec_e.realized, rec_e.chosen)
    L_e   = realized_min_path_loss(rec_e.realized, M_SA)
    exp3_curve = cum_e - L_e

    fpop_curves = {}
    for cdf in CONF_DELTAS_FPOP:
        rec_f = RecordingAdversary(AdaptiveAdversary(base, alpha=alpha,
                                                      eta_adv=ETA_ADV), T=T)
        run_fpop(W=W, T=T, slip=0.0, seed=seed,
                 eta=ETA_FPOP, conf_delta=cdf,
                 reward_stream=rec_f, sa_order=SA_ORDER)
        cum_f = reconstruct_cum_alg_loss(rec_f.realized, rec_f.chosen)
        L_f   = realized_min_path_loss(rec_f.realized, M_SA)
        fpop_curves[cdf] = cum_f - L_f
    return exp3_curve, fpop_curves


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 72)
    print(f"  FPOP conf_delta ablation under adaptive adversary  "
          f"(W={W}, T={T}, seeds={SEEDS}, eta_adv={ETA_ADV}, "
          f"eta_fpop={ETA_FPOP})")
    print(f"  base = Bernoulli var=1/12 (c_B={C_BERN:.3f}), gap=0")
    print(f"  alphas           = {ALPHAS}")
    print(f"  fpop conf_deltas = {CONF_DELTAS_FPOP}")
    print(f"  comparator: best-fixed-path-in-hindsight on realized stream")
    print("=" * 72)

    exp3_curves = np.zeros((len(ALPHAS), SEEDS, T))
    fpop_curves = np.zeros((len(ALPHAS), len(CONF_DELTAS_FPOP), SEEDS, T))

    for ai, alpha in enumerate(ALPHAS):
        t0 = time.time()
        for s in range(SEEDS):
            ec, fcs = run_seed(s, float(alpha))
            exp3_curves[ai, s] = ec
            for di, cdf in enumerate(CONF_DELTAS_FPOP):
                fpop_curves[ai, di, s] = fcs[cdf]
        dt = time.time() - t0
        e_final = exp3_curves[ai, :, -1]
        line = (f"  alpha={alpha:>4.2f}  "
                f"EXP3 final={e_final.mean():7.1f}±{e_final.std():5.1f}  ")
        for di, cdf in enumerate(CONF_DELTAS_FPOP):
            ff = fpop_curves[ai, di, :, -1]
            line += f"FPOP(conf_δ={cdf:g})={ff.mean():6.1f}±{ff.std():4.1f}  "
        line += f"({dt:.1f}s)"
        print(line)

    for ai, alpha in enumerate(ALPHAS):
        em = exp3_curves[ai].mean(0)
        assert em.min() >= -1e-9, \
            f"α={alpha} EXP3 mean went negative: {em.min():.3e}"
        for di, cdf in enumerate(CONF_DELTAS_FPOP):
            fm = fpop_curves[ai, di].mean(0)
            assert fm.min() >= -1e-9, \
                f"α={alpha}, conf_δ={cdf} FPOP mean went negative: {fm.min():.3e}"
    print("  Sign sanity: every (α, conf_δ) mean curve has min ≥ -1e-9")


    def _panel(ax, exp3, fpop, show_xlabel, show_ylabel):
        x = np.arange(1, T + 1)
        em, esd = exp3.mean(0), exp3.std(0)
        fm, fsd = fpop.mean(0), fpop.std(0)
        ax.plot(x, em, color=COL_EXP3, lw=1.4, ls="--",
                label=f"EXP3 (final={em[-1]:.0f}±{esd[-1]:.0f})")
        ax.fill_between(x, em - esd, em + esd, color=COL_EXP3, alpha=0.15)
        ax.plot(x, fm, color=COL_FPOP, lw=1.4,
                label=f"FPOP (final={fm[-1]:.0f}±{fsd[-1]:.0f})")
        ax.fill_between(x, fm - fsd, fm + fsd, color=COL_FPOP, alpha=0.15)
        ax.axhline(0, color="gray", lw=0.7, ls=":")
        if show_xlabel:
            ax.set_xlabel("Round t")
        if show_ylabel:
            ax.set_ylabel("Cumulative regret")
        ax.legend(fontsize=7, loc="upper left")
        ax.grid(alpha=0.3)


    n_rows, n_cols = len(CONF_DELTAS_FPOP), len(ALPHAS)
    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(3.6 * n_cols, 2.6 * n_rows),
                             sharey=True, sharex=True)
    for ri, cdf in enumerate(CONF_DELTAS_FPOP):
        for ci, alpha in enumerate(ALPHAS):
            ax = axes[ri, ci]
            _panel(ax, exp3_curves[ci], fpop_curves[ci, ri],
                   show_xlabel=(ri == n_rows - 1),
                   show_ylabel=(ci == 0))
            if ri == 0:
                ax.set_title(f"α = {alpha:g}", fontsize=11, fontweight="bold")
        axes[ri, 0].annotate(f"conf_δ = {cdf:g}", xy=(-0.32, 0.5),
                             xycoords="axes fraction",
                             ha="center", va="center",
                             rotation=90, fontsize=11, fontweight="bold")

    fig.suptitle(f"Bottleneck (W={W}): FPOP conf_δ ablation under reactive "
                 f"adversary (leader-punishing EMA, η_adv={ETA_ADV}, "
                 f"FPOP η fixed at {ETA_FPOP}): regret vs α — mean ± std over "
                 f"{SEEDS} seeds, T={T}\n"
                 f"comparator = best fixed path in hindsight on the realized "
                 f"emitted stream  |  base = Bernoulli at var=1/12 (gap=0)",
                 fontweight="bold", fontsize=12)
    fig.tight_layout(rect=(0.025, 0, 1, 0.965))

    out = os.path.join(_here, "figures", "policy_regret_delta_sweep.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"\nSaved: {out}")
