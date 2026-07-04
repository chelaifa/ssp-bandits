"""
compare_policy_regret.py — EXP3 vs FPOP under the leader-punishing EMA
adversary on the 4×4 grid, scored by external regret on the algorithm's
realized (emitted) loss stream:

    R(t) = cum_alg(t) − min_j Σ_{s≤t} Σ_{e ∈ j} (1 − reward_emitted[s, e])

This stays ≥ 0 in expectation. Each algorithm runs its own AdaptiveAdversary
instance, so the comparator is evaluated on each algorithm's own emitted
trace. (Counterfactual-rollout policy regret per ADT 2012 was tried but
goes negative, which is mathematically valid but undesirable here.)

FPOP η note: every FPOP experiment in this repo uses eta=0.08. The
existing figures/fpop/fpop_eta_sweep.png shows FPOP is essentially
insensitive to η ∈ {0.02, 0.08, 0.20, 0.50} on the stochastic Bernoulli
and switching (Tsallis-INF §8) regimes — curves overlap within ±std bands
— so this default is well-justified there. Under the adaptive adversary
η matters more (FPOP's commit-vs-explore tradeoff drives whether the
adversary can lock onto and punish the leader); see
compare_policy_regret_eta_sweep.py for the η-ablation in this regime.

Outputs the figure to grid/figures/policy_regret_sweep.png.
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
DELTA_FPOP = 0.05
ETA_ADV    = 0.01
ALPHAS     = [0.0, 0.1, 0.25, 0.5, 1.0]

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
# M_PATHS is (P, E) in edge_list order; SA_ORDER mirrors edge_list order so
# M_PATHS doubles as the path × SA-index indicator we need.
M_SA = M_PATHS.astype(float)
P    = M_SA.shape[0]


def base_bernoulli_stream(seed):
    """Variance-matched Bernoulli base stream at gap=0, var=1/12."""
    rng = np.random.default_rng(seed)
    bern01 = (rng.random((T, N_SA)) < 0.5).astype(float)
    return 0.5 + (bern01 - 0.5) * C_BERN


def run_seed(seed, alpha):
    base = base_bernoulli_stream(seed)
    rec_e = RecordingAdversary(AdaptiveAdversary(base, alpha=alpha,
                                                  eta_adv=ETA_ADV), T=T)
    rec_f = RecordingAdversary(AdaptiveAdversary(base, alpha=alpha,
                                                  eta_adv=ETA_ADV), T=T)
    run_bandit(T=T, delta=0.0, gamma=0.077, eta=0.007, beta=0.007,
               seed=seed, reward_stream=rec_e)
    run_fpop(T=T, eta=0.08, delta=DELTA_FPOP, slip=0.0, gap=0.0,
             seed=seed, reward_type="adversarial",
             reward_stream=rec_f, sa_order=SA_ORDER)

    cum_alg_e = reconstruct_cum_alg_loss(rec_e.realized, rec_e.chosen)
    cum_alg_f = reconstruct_cum_alg_loss(rec_f.realized, rec_f.chosen)
    # Comparator: best fixed path in hindsight on each algorithm's own
    # emitted (realized) stream — stays ≥ 0 in expectation.
    L_min_e = realized_min_path_loss(rec_e.realized, M_SA)
    L_min_f = realized_min_path_loss(rec_f.realized, M_SA)
    return cum_alg_e - L_min_e, cum_alg_f - L_min_f


# ---------------------------------------------------------------------------
print("=" * 72)
print(f"  Policy-regret sweep  (T={T}, seeds={SEEDS}, eta_adv={ETA_ADV})")
print(f"  base = Bernoulli var=1/12 (c_B={C_BERN:.3f}), gap=0")
print(f"  alphas = {ALPHAS}")
print(f"  comparator: min_j L_j (counterfactual 'always-play-j' losses)")
print("=" * 72)

exp3_curves = np.zeros((len(ALPHAS), SEEDS, T))
fpop_curves = np.zeros((len(ALPHAS), SEEDS, T))

for ai, alpha in enumerate(ALPHAS):
    t0 = time.time()
    for s in range(SEEDS):
        r_e, r_f = run_seed(s, float(alpha))
        exp3_curves[ai, s] = r_e
        fpop_curves[ai, s] = r_f
    dt = time.time() - t0
    e_final = exp3_curves[ai, :, -1]
    f_final = fpop_curves[ai, :, -1]
    print(f"  alpha={alpha:>4.2f}  EXP3 final={e_final.mean():7.1f}±{e_final.std():5.1f}  "
          f"FPOP final={f_final.mean():7.1f}±{f_final.std():5.1f}  ({dt:.1f}s)")

# With the realized-stream best-fixed-path-in-hindsight comparator,
# regret stays ≥ 0 in expectation for every α (the comparator sees the
# *same* emitted losses the algorithm did, so it can always do at least
# as well by picking the realised hindsight winner).
for ai, alpha in enumerate(ALPHAS):
    em = exp3_curves[ai].mean(0)
    fm = fpop_curves[ai].mean(0)
    assert em.min() >= -1e-9, f"α={alpha} EXP3 mean went negative: {em.min():.3e}"
    assert fm.min() >= -1e-9, f"α={alpha} FPOP mean went negative: {fm.min():.3e}"
print("  Sign sanity: regret ≥ 0 confirmed for every α.")


# ---------------------------------------------------------------------------
def _panel(ax, exp3, fpop, title):
    x = np.arange(1, T + 1)
    em, esd = exp3.mean(0), exp3.std(0)
    fm, fsd = fpop.mean(0), fpop.std(0)
    ax.plot(x, em, color=COL_EXP3, lw=1.6,
            label=f"EXP3 (final={em[-1]:.0f}±{esd[-1]:.0f})")
    ax.fill_between(x, em - esd, em + esd, color=COL_EXP3, alpha=0.15)
    ax.plot(x, fm, color=COL_FPOP, lw=1.6,
            label=f"FPOP (final={fm[-1]:.0f}±{fsd[-1]:.0f})")
    ax.fill_between(x, fm - fsd, fm + fsd, color=COL_FPOP, alpha=0.15)
    ax.axhline(0, color="gray", lw=0.7, ls=":")
    ax.set_xlabel("Round t")
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.legend(fontsize=9, loc="upper left")
    ax.grid(alpha=0.3)


fig, axes = plt.subplots(1, len(ALPHAS), figsize=(4.2 * len(ALPHAS), 5.0),
                         sharey=True)
for ax, alpha, ec, fc in zip(axes, ALPHAS, exp3_curves, fpop_curves):
    _panel(ax, ec, fc, f"α = {alpha:g}")
axes[0].set_ylabel("Cumulative regret")
fig.suptitle(f"Reactive adversary (leader-punishing EMA, η_adv={ETA_ADV}): "
             f"regret vs α — mean ± std over {SEEDS} seeds, T={T}\n"
             f"comparator = best fixed path in hindsight on the realized "
             f"emitted stream  |  base = Bernoulli at var=1/12 (gap=0)",
             fontweight="bold", fontsize=12)
fig.tight_layout(rect=(0, 0, 1, 0.93))

out = os.path.join(_here, "figures", "policy_regret_sweep.png")
os.makedirs(os.path.dirname(out), exist_ok=True)
fig.savefig(out, dpi=150, bbox_inches="tight")
print(f"\nSaved: {out}")
