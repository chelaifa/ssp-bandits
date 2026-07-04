"""
compare_policy_regret_eta_sweep.py — FPOP η ablation under the leader-
punishing EMA adversary on the parallel-paths DAG (K=20, L=6).

Companion to [compare_policy_regret.py](compare_policy_regret.py). Same
adversary, same comparator (best fixed path in hindsight on each
algorithm's realized emitted stream — stays ≥ 0 in expectation), same α
grid, same T/seeds. The single difference: we sweep FPOP's η across ~3
orders of magnitude and lay out the result as a (η × α) grid — one row
per η, one column per α — with EXP3 overlaid in each panel as a
reference.

Mirrors [grid/compare_policy_regret_eta_sweep.py](../grid/compare_policy_regret_eta_sweep.py)
exactly in config; the only material API difference is that parallel
FPOP uses **conf_delta** for the optimism radius (the rename of grid's
`delta`).

Outputs the figure to parallel/figures/policy_regret_eta_sweep.png.
"""
import sys, os, time
import numpy as np

_here = os.path.dirname(os.path.abspath(__file__))
_root = os.path.dirname(_here)
# Grid first so its policy_regret.py is the one we import; the parallel
# directory is added too so the local _adv runners are importable.
sys.path.insert(0, os.path.join(_root, "grid"))
sys.path.insert(0, _here)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from bandit_parallel_adv import run_bandit
from fpop_parallel_adv   import run_fpop
from bandit_parallel     import make_parallel
from adv_adversary       import AdaptiveAdversary
from policy_regret       import (RecordingAdversary,
                                 reconstruct_cum_alg_loss,
                                 realized_min_path_loss)


# ---------------------------------------------------------------------------
T               = 10000
SEEDS           = 8
K               = 20
L               = 6
CONF_DELTA_FPOP = 0.05
ETA_ADV         = 0.01
ALPHAS          = [0.0, 0.1, 0.25, 0.5, 1.0]
# Span ~3 orders of magnitude: very near-greedy (0.005) to very diffuse (2.0).
ETAS_FPOP       = [0.005, 0.01, 0.02, 0.05, 2.0]

V_FIXED = 1.0 / 12.0
C_BERN  = 2.0 * np.sqrt(V_FIXED)

COL_EXP3 = "#c0392b"
COL_FPOP = "#1f6391"


# ---------------------------------------------------------------------------
def build_sa_order(K, L):
    """Canonical column ordering = bandit edge order: col k*L+d."""
    sa_order = []
    for k in range(K):
        sa_order.append(("S", k))                       # d=0
        for d in range(1, L):
            sa_order.append((f"N({k},{d})", 0))         # d>=1
    return sa_order


PROB     = make_parallel(K, L)
M_SA     = PROB['M'].astype(float)        # (P=K, E=K*L) in canonical order
P        = M_SA.shape[0]
N_SA     = M_SA.shape[1]
SA_ORDER = build_sa_order(K, L)
assert len(SA_ORDER) == N_SA


def base_bernoulli_stream(seed):
    """Variance-matched Bernoulli base stream at gap=0, var=1/12 — same
    construction as compare_policy_regret.py so curves are directly
    comparable."""
    rng = np.random.default_rng(seed)
    bern01 = (rng.random((T, N_SA)) < 0.5).astype(float)
    return 0.5 + (bern01 - 0.5) * C_BERN


def run_seed(seed, alpha):
    """One realisation: EXP3 reference + FPOP at each η, all against
    fresh AdaptiveAdversary instances (so EMAs don't bleed across runs)."""
    base = base_bernoulli_stream(seed)

    # EXP3 reference (default hyperparameters — matches existing
    # compare_policy_regret.py for direct comparability).
    rec_e = RecordingAdversary(AdaptiveAdversary(base, alpha=alpha,
                                                  eta_adv=ETA_ADV), T=T)
    run_bandit(K=K, L=L, T=T, seed=seed, reward_stream=rec_e)
    cum_e = reconstruct_cum_alg_loss(rec_e.realized, rec_e.chosen)
    L_e   = realized_min_path_loss(rec_e.realized, M_SA)
    exp3_curve = cum_e - L_e

    # FPOP at each η
    fpop_curves = {}
    for eta_f in ETAS_FPOP:
        rec_f = RecordingAdversary(AdaptiveAdversary(base, alpha=alpha,
                                                      eta_adv=ETA_ADV), T=T)
        run_fpop(K=K, L=L, T=T, eta=eta_f, conf_delta=CONF_DELTA_FPOP,
                 slip=0.0, seed=seed,
                 reward_stream=rec_f, sa_order=SA_ORDER)
        cum_f = reconstruct_cum_alg_loss(rec_f.realized, rec_f.chosen)
        L_f   = realized_min_path_loss(rec_f.realized, M_SA)
        fpop_curves[eta_f] = cum_f - L_f
    return exp3_curve, fpop_curves


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 72)
    print(f"  FPOP η ablation under adaptive adversary  "
          f"(K={K}, L={L}, T={T}, seeds={SEEDS}, eta_adv={ETA_ADV})")
    print(f"  base = Bernoulli var=1/12 (c_B={C_BERN:.3f}), gap=0")
    print(f"  alphas    = {ALPHAS}")
    print(f"  fpop etas = {ETAS_FPOP}")
    print(f"  comparator: best-fixed-path-in-hindsight on realized stream")
    print("=" * 72)

    exp3_curves = np.zeros((len(ALPHAS), SEEDS, T))
    fpop_curves = np.zeros((len(ALPHAS), len(ETAS_FPOP), SEEDS, T))

    for ai, alpha in enumerate(ALPHAS):
        t0 = time.time()
        for s in range(SEEDS):
            ec, fcs = run_seed(s, float(alpha))
            exp3_curves[ai, s] = ec
            for ei, eta_f in enumerate(ETAS_FPOP):
                fpop_curves[ai, ei, s] = fcs[eta_f]
        dt = time.time() - t0
        e_final = exp3_curves[ai, :, -1]
        line = (f"  alpha={alpha:>4.2f}  "
                f"EXP3 final={e_final.mean():7.1f}±{e_final.std():5.1f}  ")
        for ei, eta_f in enumerate(ETAS_FPOP):
            ff = fpop_curves[ai, ei, :, -1]
            line += f"FPOP(η={eta_f:g})={ff.mean():6.1f}±{ff.std():4.1f}  "
        line += f"({dt:.1f}s)"
        print(line)

    # Sign sanity (mean curves stay ≥ 0).
    for ai, alpha in enumerate(ALPHAS):
        em = exp3_curves[ai].mean(0)
        assert em.min() >= -1e-9, \
            f"α={alpha} EXP3 mean went negative: {em.min():.3e}"
        for ei, eta_f in enumerate(ETAS_FPOP):
            fm = fpop_curves[ai, ei].mean(0)
            assert fm.min() >= -1e-9, \
                f"α={alpha}, η={eta_f} FPOP mean went negative: {fm.min():.3e}"
    print("  Sign sanity: every (α, η) mean curve has min ≥ -1e-9")

    print("\n" + "=" * 72)
    print("  Per-η final-regret summary (mean over seeds at t=T)")
    print("=" * 72)
    header = "  η".ljust(10) + "".join(f"α={a:<5g} gap   " for a in ALPHAS) + "mean|gap|"
    print(header)
    for ei, eta_f in enumerate(ETAS_FPOP):
        row = f"  {eta_f:<8g}"
        gaps = []
        for ai, alpha in enumerate(ALPHAS):
            ef = exp3_curves[ai, :, -1].mean()
            ff = fpop_curves[ai, ei, :, -1].mean()
            gap = ff - ef
            gaps.append(abs(gap))
            row += f"{gap:+7.1f}         "
        row += f"{np.mean(gaps):7.1f}"
        print(row)
    mean_abs_gap_per_eta = np.array([
        np.mean([abs(fpop_curves[ai, ei, :, -1].mean()
                     - exp3_curves[ai, :, -1].mean())
                 for ai in range(len(ALPHAS))])
        for ei in range(len(ETAS_FPOP))
    ])
    closest_ei = int(np.argmin(mean_abs_gap_per_eta))
    print(f"\n  closest-to-EXP3 η = {ETAS_FPOP[closest_ei]:g} "
          f"(mean |gap| over α = {mean_abs_gap_per_eta[closest_ei]:.1f})")
    print(f"  theory-optimal η = 1/sqrt(T) = {1.0/np.sqrt(T):.5f}")
    print("=" * 72)


    # ---------------------------------------------------------------------------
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


    n_rows, n_cols = len(ETAS_FPOP), len(ALPHAS)
    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(3.6 * n_cols, 2.6 * n_rows),
                             sharey=True, sharex=True)
    for ri, eta_f in enumerate(ETAS_FPOP):
        for ci, alpha in enumerate(ALPHAS):
            ax = axes[ri, ci]
            _panel(ax, exp3_curves[ci], fpop_curves[ci, ri],
                   show_xlabel=(ri == n_rows - 1),
                   show_ylabel=(ci == 0))
            if ri == 0:
                ax.set_title(f"α = {alpha:g}", fontsize=11, fontweight="bold")
        # Row label on the leftmost panel of each row (η).
        axes[ri, 0].annotate(f"η = {eta_f:g}", xy=(-0.32, 0.5),
                             xycoords="axes fraction",
                             ha="center", va="center",
                             rotation=90, fontsize=11, fontweight="bold")

    fig.suptitle(f"Parallel paths (K={K}, L={L}): FPOP η ablation under "
                 f"reactive adversary (leader-punishing EMA, η_adv={ETA_ADV}): "
                 f"regret vs α — mean ± std over {SEEDS} seeds, T={T}\n"
                 f"comparator = best fixed path in hindsight on the realized "
                 f"emitted stream  |  base = Bernoulli at var=1/12 (gap=0)",
                 fontweight="bold", fontsize=12)
    fig.tight_layout(rect=(0.025, 0, 1, 0.965))

    out = os.path.join(_here, "figures", "policy_regret_eta_sweep.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"\nSaved: {out}")
