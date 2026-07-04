"""
compare_policy_regret_delta_sweep.py — FPOP δ ablation under the leader-
punishing EMA adversary on the 4×4 grid.

Companion to compare_policy_regret_eta_sweep.py. Same adversary, same
comparator, same α grid, same T/seeds, η fixed at the default 0.08.
The single difference: we sweep FPOP's δ (confidence parameter feeding
the optimism radius rad ≈ √(2|nxt|·log(2T|S|/δ) / n)) and lay out the
result as a (δ × α) grid — one row per δ, one column per α — with EXP3
overlaid in each panel as a reference.

Motivation: the η ablation (figures/policy_regret_eta_sweep.png) showed
FPOP is insensitive to η across {0.005, …, 2.0} against the adaptive
adversary. The remaining genuine FPOP knob is δ, which controls the
optimism radius — a *different* exploration mechanism (transition-shift
optimism rather than reward-perturbation FPL). This sweep tests whether
that other exploration channel can recover FPOP's competitiveness.
Expected story (per the structural argument: FPOP only re-draws Y at
episode boundaries, so the EMA adversary has hundreds of rounds to
lock onto each leader): δ doesn't help either.

Outputs the figure to grid/figures/policy_regret_delta_sweep.png.
"""
import sys, os, time
import numpy as np

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from bandit_grid_adv import run as run_bandit, edge_list, M as M_PATHS
from fpop_grid_adv   import run_fpop, SA, OPT
from adv_adversary   import AdaptiveAdversary
from policy_regret   import (RecordingAdversary,
                             reconstruct_cum_alg_loss,
                             realized_min_path_loss)


# ---------------------------------------------------------------------------
T          = 10000
SEEDS      = 8
ETA_FPOP   = 0.08
ETA_ADV    = 0.01
ALPHAS     = [0.0, 0.1, 0.25, 0.5, 1.0]
# Span ~3 orders of magnitude around the default 0.05.
DELTAS_FPOP = [0.001, 0.01, 0.05, 0.2, 0.5]

EXP3_HYP   = dict(delta=0.0, gamma=0.077, eta=0.007, beta=0.007)

V_FIXED = 1.0 / 12.0
C_BERN  = 2.0 * np.sqrt(V_FIXED)

COL_EXP3 = "#c0392b"
COL_FPOP = "#1f6391"


# ---------------------------------------------------------------------------
def edge_to_sa(edge):
    (r, c), (rp, cp) = edge
    a = 0 if cp == c + 1 else 1
    return ((r, c), a)


SA_ORDER = [edge_to_sa(e) for e in edge_list]
N_SA     = len(SA_ORDER)
assert set(SA_ORDER) == set(SA)
M_SA = M_PATHS.astype(float)
P    = M_SA.shape[0]


def base_bernoulli_stream(seed):
    """Variance-matched Bernoulli base stream at gap=0, var=1/12 — same
    construction as compare_policy_regret.py so curves are directly
    comparable."""
    rng = np.random.default_rng(seed)
    bern01 = (rng.random((T, N_SA)) < 0.5).astype(float)
    return 0.5 + (bern01 - 0.5) * C_BERN


def run_seed(seed, alpha):
    """One realisation: EXP3 reference + FPOP at each δ, all against
    fresh AdaptiveAdversary instances (so EMAs don't bleed across runs)."""
    base = base_bernoulli_stream(seed)

    # EXP3 reference
    rec_e = RecordingAdversary(AdaptiveAdversary(base, alpha=alpha,
                                                  eta_adv=ETA_ADV), T=T)
    run_bandit(T=T, seed=seed, reward_stream=rec_e, **EXP3_HYP)
    cum_e = reconstruct_cum_alg_loss(rec_e.realized, rec_e.chosen)
    L_e   = realized_min_path_loss(rec_e.realized, M_SA)
    exp3_curve = cum_e - L_e

    # FPOP at each δ
    fpop_curves = {}
    for delta_f in DELTAS_FPOP:
        rec_f = RecordingAdversary(AdaptiveAdversary(base, alpha=alpha,
                                                      eta_adv=ETA_ADV), T=T)
        run_fpop(T=T, eta=ETA_FPOP, delta=delta_f, slip=0.0, gap=0.0,
                 seed=seed, reward_type="adversarial",
                 reward_stream=rec_f, sa_order=SA_ORDER)
        cum_f = reconstruct_cum_alg_loss(rec_f.realized, rec_f.chosen)
        L_f   = realized_min_path_loss(rec_f.realized, M_SA)
        fpop_curves[delta_f] = cum_f - L_f
    return exp3_curve, fpop_curves


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 72)
    print(f"  FPOP δ ablation under adaptive adversary  "
          f"(T={T}, seeds={SEEDS}, eta_adv={ETA_ADV}, eta_fpop={ETA_FPOP})")
    print(f"  base = Bernoulli var=1/12 (c_B={C_BERN:.3f}), gap=0")
    print(f"  alphas      = {ALPHAS}")
    print(f"  fpop deltas = {DELTAS_FPOP}")
    print(f"  comparator: best-fixed-path-in-hindsight on realized stream")
    print("=" * 72)

    exp3_curves = np.zeros((len(ALPHAS), SEEDS, T))
    fpop_curves = np.zeros((len(ALPHAS), len(DELTAS_FPOP), SEEDS, T))

    for ai, alpha in enumerate(ALPHAS):
        t0 = time.time()
        for s in range(SEEDS):
            ec, fcs = run_seed(s, float(alpha))
            exp3_curves[ai, s] = ec
            for di, delta_f in enumerate(DELTAS_FPOP):
                fpop_curves[ai, di, s] = fcs[delta_f]
        dt = time.time() - t0
        e_final = exp3_curves[ai, :, -1]
        line = (f"  alpha={alpha:>4.2f}  "
                f"EXP3 final={e_final.mean():7.1f}±{e_final.std():5.1f}  ")
        for di, delta_f in enumerate(DELTAS_FPOP):
            ff = fpop_curves[ai, di, :, -1]
            line += f"FPOP(δ={delta_f:g})={ff.mean():6.1f}±{ff.std():4.1f}  "
        line += f"({dt:.1f}s)"
        print(line)

    # Sign sanity (mean curves stay ≥ 0).
    for ai, alpha in enumerate(ALPHAS):
        em = exp3_curves[ai].mean(0)
        assert em.min() >= -1e-9, \
            f"α={alpha} EXP3 mean went negative: {em.min():.3e}"
        for di, delta_f in enumerate(DELTAS_FPOP):
            fm = fpop_curves[ai, di].mean(0)
            assert fm.min() >= -1e-9, \
                f"α={alpha}, δ={delta_f} FPOP mean went negative: {fm.min():.3e}"
    print("  Sign sanity: every (α, δ) mean curve has min ≥ -1e-9")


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


    n_rows, n_cols = len(DELTAS_FPOP), len(ALPHAS)
    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(3.6 * n_cols, 2.6 * n_rows),
                             sharey=True, sharex=True)
    for ri, delta_f in enumerate(DELTAS_FPOP):
        for ci, alpha in enumerate(ALPHAS):
            ax = axes[ri, ci]
            _panel(ax, exp3_curves[ci], fpop_curves[ci, ri],
                   show_xlabel=(ri == n_rows - 1),
                   show_ylabel=(ci == 0))
            if ri == 0:
                ax.set_title(f"α = {alpha:g}", fontsize=11, fontweight="bold")
        # Row label on the leftmost panel of each row (δ).
        axes[ri, 0].annotate(f"δ = {delta_f:g}", xy=(-0.32, 0.5),
                             xycoords="axes fraction",
                             ha="center", va="center",
                             rotation=90, fontsize=11, fontweight="bold")

    fig.suptitle(f"FPOP δ ablation under reactive adversary (leader-punishing "
                 f"EMA, η_adv={ETA_ADV}, FPOP η fixed at {ETA_FPOP}): regret "
                 f"vs α — mean ± std over {SEEDS} seeds, T={T}\n"
                 f"comparator = best fixed path in hindsight on the realized "
                 f"emitted stream  |  base = Bernoulli at var=1/12 (gap=0)",
                 fontweight="bold", fontsize=12)
    fig.tight_layout(rect=(0.025, 0, 1, 0.965))

    out = os.path.join(_here, "figures", "policy_regret_delta_sweep.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"\nSaved: {out}")
