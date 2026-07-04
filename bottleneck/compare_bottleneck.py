"""
compare_bottleneck.py — Fair EXP3 vs FPOP comparison on the bottleneck DAG.

Mirrors grid/compare_exp3_fpop.py and parallel/compare_parallel.py: two
regimes (weak vs strong signal) × two stream types (stochastic vs
adversarial), four curves per panel.

  - Deterministic transitions (slip = 0).
  - Two scale-matched loss streams per seed:
      * stochastic:  Bernoulli losses per (s,a), opt-path edges have lower mean
      * adversarial: U[0,1] per (s,a), shifted ±gap/2 on opt vs non-opt
  - Comparator: best fixed path in hindsight on the realised stream.

The bottleneck DAG has W*W paths but only 2 MDP decisions (at S and at B),
so DP decomposition gives modest advantage on top of the feedback gap.

Outputs:
  bottleneck_regimes_W{W}.png         — main 2-panel figure (weak vs strong)
  bottleneck_W_sweep.png              — strong-regime W sweep
  bottleneck_mechanism_W{W_viz}.png   — convergence snapshots
  + printed summary table
"""
import sys, os, time
import numpy as np

_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_root, "bottleneck"))

_here = os.path.dirname(os.path.abspath(__file__))
_figdir = os.path.join(_here, "figures")
os.makedirs(_figdir, exist_ok=True)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from bandit_bottleneck import run_bandit, default_hypers as bandit_hypers, make_problem
from fpop_bottleneck   import run_fpop as run_fpop_bn, build_ssp

# ---------------------------------------------------------------------------
T          = 5000
SEEDS      = 10
W_MAIN     = 4
GAP_WEAK   = 0.0
GAP_STRONG = 0.25
Ws_SWEEP   = [3, 4, 5, 6]

COL_EXP3_STO = "#c0392b"
COL_EXP3_ADV = "#e74c3c"
COL_FPOP_STO = "#1f6391"
COL_FPOP_ADV = "#3498db"

BANDIT_HYPERS = {
    3: dict(eta=0.015, gamma=0.10, beta=0.007),
    4: dict(eta=0.015, gamma=0.10, beta=0.007),
    5: dict(eta=0.015, gamma=0.10, beta=0.007),
    6: dict(eta=0.015, gamma=0.10, beta=0.007),
}


# ---------------------------------------------------------------------------
# Bijection check: bandit edge_list[i] <-> FPOP SA[i].
# Both enumerate (S->A_i, A_i->B, B->C_j, C_j->T) in the same order.
# ---------------------------------------------------------------------------
def verify_bijection(W):
    prob = make_problem(W)
    ssp  = build_ssp(W)
    edge_list = prob['edge_list']
    SA = ssp['SA']
    assert len(edge_list) == len(SA)
    for i, ((s, a), (u, v)) in enumerate(zip(SA, edge_list)):
        tgt = ssp['succ'](s, a)
        assert (s, tgt) == (u, v), f"W={W} bijection mismatch at {i}"


for W in set(Ws_SWEEP + [W_MAIN]):
    verify_bijection(W)


# ---------------------------------------------------------------------------
# Scale-matched stream construction. Optimal path uses (S,0)->(A_0,0)->
# (B,0)->(C_0,0): edge indices 0, W, 2W, 3W. opt edges have lower loss.
# ---------------------------------------------------------------------------
def opt_mask_bn(W):
    m = np.zeros(4 * W, dtype=bool)
    m[0] = m[W] = m[2 * W] = m[3 * W] = True
    return m


def shared_streams(seed, T, W, gap):
    """Return (sto_stream, adv_stream), each shape (T, 4W)."""
    om = opt_mask_bn(W)
    rng_s = np.random.default_rng(seed)
    sto_stream = (rng_s.random((T, 4 * W))
                  < np.where(om, 0.5 - gap / 2, 0.5 + gap / 2)
                  ).astype(float)
    rng_a = np.random.default_rng(seed + 10_000)
    u = rng_a.random((T, 4 * W))
    adv_stream = np.clip(u + np.where(om, -gap / 2, gap / 2),
                         0.0, 1.0)
    return sto_stream, adv_stream


def run_seed(seed, W, gap):
    sto_stream, adv_stream = shared_streams(seed, T, W, gap)
    hyp = BANDIT_HYPERS[W]
    e_sto, _ = run_bandit(W=W, T=T, seed=seed, hypers=hyp,
                          losses_stream=sto_stream)
    e_adv, _ = run_bandit(W=W, T=T, seed=seed, hypers=hyp,
                          losses_stream=adv_stream)
    f_sto    = run_fpop_bn(W=W, T=T, slip=0.0, seed=seed,
                           losses_stream=sto_stream)
    f_adv    = run_fpop_bn(W=W, T=T, slip=0.0, seed=seed,
                           losses_stream=adv_stream)
    return e_sto, e_adv, f_sto, f_adv


def run_all_seeds(W, gap, label):
    print(f"  [{label}] W={W}, gap={gap}, {SEEDS} seeds × T={T} ...",
          end=" ", flush=True)
    t0 = time.time()
    es, ea, fs, fa = [], [], [], []
    for s in range(SEEDS):
        a, b, c, d = run_seed(s, W, gap)
        es.append(a); ea.append(b); fs.append(c); fa.append(d)
    print(f"done in {time.time()-t0:.1f}s")
    return (np.array(es), np.array(ea), np.array(fs), np.array(fa))


# ---------------------------------------------------------------------------
print("=" * 72)
print("  Bottleneck DAG: EXP3 vs FPOP (scale-matched, full-info FPOP)")
print(f"  T={T}, seeds={SEEDS}, W={W_MAIN}, two regimes")
print("=" * 72)

weak   = run_all_seeds(W_MAIN, GAP_WEAK,   "weak")
strong = run_all_seeds(W_MAIN, GAP_STRONG, "strong")


def _summary(label, gap, arrs):
    e_sto, e_adv, f_sto, f_adv = arrs
    print(f"\n  {label} regime (gap={gap}):")
    print(f"    EXP3 Bernoulli final regret: {e_sto.mean(0)[-1]:7.1f} ± {e_sto.std(0)[-1]:5.1f}")
    print(f"    EXP3 Uniform   final regret: {e_adv.mean(0)[-1]:7.1f} ± {e_adv.std(0)[-1]:5.1f}")
    print(f"    FPOP Bernoulli final regret: {f_sto.mean(0)[-1]:7.1f} ± {f_sto.std(0)[-1]:5.1f}")
    print(f"    FPOP Uniform   final regret: {f_adv.mean(0)[-1]:7.1f} ± {f_adv.std(0)[-1]:5.1f}")

_summary("Weak",   GAP_WEAK,   weak)
_summary("Strong", GAP_STRONG, strong)


x = np.arange(1, T + 1)


def _panel(ax, curves, title):
    """curves: list of (arr, color, label) tuples."""
    for arr, color, label in curves:
        m, sd = arr.mean(0), arr.std(0)
        ax.plot(x, m, color=color, lw=1.6,
                label=f"{label}  (final={m[-1]:.0f}±{sd[-1]:.0f})")
        ax.fill_between(x, m - sd, m + sd, color=color, alpha=0.12)
    ax.axhline(0, color="gray", lw=0.7, ls=":")
    ax.set_xlabel("Round t")
    ax.set_ylabel("Cumulative regret")
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.legend(fontsize=9, loc="upper left")
    ax.grid(alpha=0.3)


fig, axes = plt.subplots(2, 2, figsize=(16, 11), sharex=True)
e_sto_w, e_adv_w, f_sto_w, f_adv_w = weak
e_sto_s, e_adv_s, f_sto_s, f_adv_s = strong
_panel(axes[0, 0],
       [(e_sto_w, COL_EXP3_STO, "EXP3"), (f_sto_w, COL_FPOP_STO, "FPOP")],
       f"Weak signal (Δ={GAP_WEAK}) — Bernoulli stream (var≈0.25)")
_panel(axes[0, 1],
       [(e_adv_w, COL_EXP3_ADV, "EXP3"), (f_adv_w, COL_FPOP_ADV, "FPOP")],
       f"Weak signal (Δ={GAP_WEAK}) — Uniform stream (var=1/12)")
_panel(axes[1, 0],
       [(e_sto_s, COL_EXP3_STO, "EXP3"), (f_sto_s, COL_FPOP_STO, "FPOP")],
       f"Strong signal (Δ={GAP_STRONG}) — Bernoulli stream (var≈0.25)")
_panel(axes[1, 1],
       [(e_adv_s, COL_EXP3_ADV, "EXP3"), (f_adv_s, COL_FPOP_ADV, "FPOP")],
       f"Strong signal (Δ={GAP_STRONG}) — Uniform stream (var=1/12)")
fig.suptitle(f"Bottleneck DAG (W={W_MAIN}, {W_MAIN**2} paths, 2 MDP decisions), "
             f"deterministic transitions — mean ± std over {SEEDS} seeds, T={T}",
             fontweight="bold", fontsize=12)
fig.tight_layout(rect=(0, 0, 1, 0.97))
out_main = os.path.join(_figdir, f"bottleneck_regimes_W{W_MAIN}.png")
fig.savefig(out_main, dpi=150, bbox_inches="tight")
print(f"\nSaved: {out_main}")


# ---------------------------------------------------------------------------
# W sweep — strong-signal regime, adv stream
# ---------------------------------------------------------------------------
print("\n[W sweep, strong regime, adv stream] ...", end=" ", flush=True)
t0 = time.time()

sweep_band = {}; sweep_fpop = {}
for W in Ws_SWEEP:
    es_all, ea_all, fs_all, fa_all = run_all_seeds(W, GAP_STRONG, f"W={W}")
    sweep_band[W] = (ea_all.mean(0), ea_all.std(0))
    sweep_fpop[W] = (fa_all.mean(0), fa_all.std(0))

fig2, (ax2a, ax2b) = plt.subplots(1, 2, figsize=(14, 5))
COLS = ["#e74c3c", "#3498db", "#2ecc71", "#9b59b6"]
for W, col in zip(Ws_SWEEP, COLS):
    bm, bsd = sweep_band[W]; fm, fsd = sweep_fpop[W]
    ax2a.plot(x, bm, color=col, lw=1.5, label=f"W={W} ({W**2} paths)")
    ax2a.fill_between(x, bm - bsd, bm + bsd, color=col, alpha=0.08)
    ax2b.plot(x, fm, color=col, lw=1.5, label=f"W={W} ({W**2} paths)")
    ax2b.fill_between(x, fm - fsd, fm + fsd, color=col, alpha=0.08)
ax2a.set_title(f"EXP3 semi-bandit (gap={GAP_STRONG} adv stream)")
ax2b.set_title(f"FPOP (full info, gap={GAP_STRONG} adv stream)")
for ax in [ax2a, ax2b]:
    ax.set_xlabel("Round t"); ax.set_ylabel("Cumulative regret")
    ax.legend(fontsize=9); ax.grid(alpha=0.3)
fig2.suptitle("Bottleneck DAG — W sweep at strong signal",
              fontweight="bold", fontsize=12)
fig2.tight_layout(rect=(0, 0, 1, 0.96))
fig2.savefig(os.path.join(_figdir, "bottleneck_W_sweep.png"),
              dpi=150, bbox_inches="tight")
print(f"{time.time()-t0:.0f}s")


# ---------------------------------------------------------------------------
# Summary table
# ---------------------------------------------------------------------------
print("\n" + "=" * 88)
print(f"{'W':>4}  {'paths':>6}  {'EXP3 adv':>14}  {'FPOP adv':>14}  {'Ratio':>7}")
print("-" * 88)
for W in Ws_SWEEP:
    bm_a, bsd_a = sweep_band[W]
    fm_a, fsd_a = sweep_fpop[W]
    ratio = bm_a[-1] / max(fm_a[-1], 0.01)
    print(f"{W:>4}  {W*W:>6}  {bm_a[-1]:>10.1f}±{bsd_a[-1]:<3.1f}  "
          f"{fm_a[-1]:>10.1f}±{fsd_a[-1]:<3.1f}  {ratio:>6.2f}×")
print("=" * 88)
print("2 MDP decisions (S and B) → modest DP advantage on top of feedback gap.")


# ---------------------------------------------------------------------------
# Mechanism figure — moderate-signal stochastic stream, W=4
# ---------------------------------------------------------------------------
GAP_VIZ_MECH = 0.05
print(f"\n[Mechanism figure, W=4, gap={GAP_VIZ_MECH} stoch] ...",
      end=" ", flush=True)
t0 = time.time()

sys.path.insert(0, os.path.join(_root, "comparisons"))
from graph_viz import draw_bottleneck
from bandit_bottleneck import run_with_history as bandit_history
from fpop_bottleneck   import run_with_history as fpop_history
import matplotlib.gridspec as gridspec

W_VIZ = 4
SEED_VIZ = 0
sto_viz, _ = shared_streams(SEED_VIZ, T, W_VIZ, GAP_VIZ_MECH)
# Asymmetric checkpoints: EXP3 wanders for the full T (semi-bandit needs
# many rounds to aggregate); FPOP locks in within ~1000 rounds (full info
# aggregates fast). Show each algorithm on its own time scale.
CPS_BANDIT = [T // 4, T // 2, 3 * T // 4, T]
CPS_FPOP   = [10, 50, 200, 1000]

_, p_hist, edge_visits_b, chosen_b, snap_b = bandit_history(
    W=W_VIZ, T=T, seed=SEED_VIZ, hypers=BANDIT_HYPERS[W_VIZ],
    losses_stream=sto_viz, checkpoints=CPS_BANDIT)
_, path_idx_f, sa_visits_f, snap_f = fpop_history(
    W=W_VIZ, T=T, slip=0.0, seed=SEED_VIZ,
    losses_stream=sto_viz, checkpoints=CPS_FPOP)

prob_viz = make_problem(W_VIZ)
M_viz = prob_viz['M']; PATHS_viz = prob_viz['PATHS']
edge_list_viz = prob_viz['edge_list']
cum_losses_all = sto_viz.sum(axis=0)
path_cum = M_viz @ cum_losses_all
best_path_idx = int(np.argmin(path_cum))
best_path_edges = PATHS_viz[best_path_idx]
P_bn = W_VIZ * W_VIZ

def _cum_visits(chosen, P):
    onehot = np.zeros((len(chosen), P), dtype=np.int64)
    onehot[np.arange(len(chosen)), chosen] = 1
    return np.cumsum(onehot, axis=0)

cum_b = _cum_visits(chosen_b,   P_bn)
cum_f = _cum_visits(path_idx_f, P_bn)
TOP_K = 4
top_b = list(np.argsort(-cum_b[-1])[:TOP_K])
top_f = list(np.argsort(-cum_f[-1])[:TOP_K])

fig3 = plt.figure(figsize=(18, 13))
fig3.suptitle(f"Bottleneck W={W_VIZ} — algorithm mechanism "
              f"(gap={GAP_VIZ_MECH} stoch, seed {SEED_VIZ})\n"
              f"EXP3 row uses LATE checkpoints (drift); "
              f"FPOP row uses EARLY checkpoints (commitment)",
              fontweight="bold", fontsize=12)
gs = gridspec.GridSpec(3, 4, figure=fig3,
                        height_ratios=[1.2, 1.0, 1.0], hspace=0.35, wspace=0.25)
cmap_paths = plt.cm.tab10
tt_arr = np.arange(1, T + 1)

def _plot_cum(ax, cum, top, best_idx, title, P):
    for k in range(P):
        if k == best_idx: continue
        if k in top:
            ax.plot(tt_arr, cum[:, k], color=cmap_paths(top.index(k) % 10),
                    lw=1.6, label=f"path #{k}")
        else:
            ax.plot(tt_arr, cum[:, k], color="lightgrey", lw=0.5, zorder=1)
    ax.plot(tt_arr, cum[:, best_idx], color="black", lw=2.4,
            label=f"best-in-hindsight (#{best_idx})", zorder=5)
    ax.set_xlim(1, T); ax.set_xlabel("Round t")
    ax.set_ylabel("Cumulative times path chosen")
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=8, loc="upper left"); ax.grid(alpha=0.3)

ax_r1_l = fig3.add_subplot(gs[0, 0:2])
ax_r1_r = fig3.add_subplot(gs[0, 2:4])
_plot_cum(ax_r1_l, cum_b, top_b, best_path_idx,
          f"EXP3: cumulative path-visit count (top-{TOP_K} coloured)", P_bn)
_plot_cum(ax_r1_r, cum_f, top_f, best_path_idx,
          f"FPOP: cumulative path-visit count (top-{TOP_K} coloured)", P_bn)

# Row 2: EXP3 at LATE checkpoints (drift)
for j, tc in enumerate(CPS_BANDIT):
    ax = fig3.add_subplot(gs[1, j])
    q_at = snap_b[tc]
    learned_b = PATHS_viz[int(np.argmax(p_hist[tc - 1]))]
    draw_bottleneck(ax, edge_list_viz, q_at.astype(float),
                    learned_b, best_path_edges, W=W_VIZ,
                    title=f"EXP3  t={tc}  ($q_e$)", cbar_label="$q_e$")

# Row 3: FPOP at EARLY checkpoints (commitment phase)
for j, tc in enumerate(CPS_FPOP):
    ax = fig3.add_subplot(gs[2, j])
    visits_at = snap_f[tc].astype(float)
    vmax = max(visits_at.max(), 1.0)
    learned_f = PATHS_viz[int(np.bincount(path_idx_f[:tc]).argmax())]
    draw_bottleneck(ax, edge_list_viz, visits_at / vmax,
                    learned_f, best_path_edges, W=W_VIZ,
                    title=f"FPOP  t={tc}  (visits / max)",
                    cbar_label="visits (norm.)")

fig3.savefig(os.path.join(_figdir, f"bottleneck_mechanism_W{W_VIZ}.png"),
              dpi=150, bbox_inches="tight")
print(f"{time.time()-t0:.0f}s")

print("\nSaved:")
print(f"  {out_main}")
print(f"  {os.path.join(_figdir, 'bottleneck_W_sweep.png')}")
print(f"  {os.path.join(_figdir, f'bottleneck_mechanism_W{W_VIZ}.png')}")
print("\nDone.")
