"""
compare_exp3_fpop.py — Fair EXP3 vs FPOP comparison on the 4×4 grid.

Two-panel figure showing both algorithms in two regimes:
  - Weak signal  (gap = 0):    noise dominates; all four curves comparable.
  - Strong signal (gap = 0.25): MDP exploits stationarity; FPOP-stoch
    flattens to O(1), EXP3 keeps growing as Õ(√T).

Both algorithms see *identical* per-round rewards on each seed, so the
only remaining difference is the feedback model (EXP3 semi-bandit vs
FPOP full information) and the algorithmic structure (path-softmax vs
state-action DP).

  - Deterministic transitions (slip = 0).
  - Two scale-matched reward streams per seed:
      * stochastic:  Bernoulli rewards per (s,a), opt edges have higher mean
      * adversarial: U[0,1] per (s,a), shifted ±gap/2 on opt vs non-opt
  - Comparator: best-fixed-path-in-hindsight on the realized stream
    (computed internally by each `run`).
"""
import sys, os, time
import numpy as np

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from bandit_grid import run as run_bandit, edge_list, PATHS, M as M_grid, run_with_history as bandit_history
from fpop_grid   import run_fpop, SA, OPT, run_with_history as fpop_history

_repo_root = os.path.dirname(_here)
sys.path.insert(0, os.path.join(_repo_root, "comparisons"))
from graph_viz import draw_grid as draw_grid_viz

# ---------------------------------------------------------------------------
T          = 10000
SEEDS      = 10
GAP_WEAK   = 0.0     # weak-signal regime: noise-dominated
GAP_STRONG = 0.25    # strong-signal regime: stationary opt edge separable
DELTA      = 0.05

COL_EXP3_STO = "#c0392b"   # EXP3 stochastic (dark red)
COL_EXP3_ADV = "#e74c3c"   # EXP3 adversarial (red)
COL_FPOP_STO = "#1f6391"   # FPOP stochastic (dark blue)
COL_FPOP_ADV = "#3498db"   # FPOP adversarial (blue)


# ---------------------------------------------------------------------------
# Canonical edge ↔ (s,a) bijection.
#   bandit_grid edge = ((r,c), (r',c')).
#   fpop_grid   (s,a) = ((r,c), 0 if right else 1).
# ---------------------------------------------------------------------------
def edge_to_sa(edge):
    (r, c), (rp, cp) = edge
    a = 0 if cp == c + 1 else 1
    return ((r, c), a)


SA_SET = set(SA)
edge_sa = [edge_to_sa(e) for e in edge_list]
assert set(edge_sa) == SA_SET, "edge ↔ (s,a) map is not a bijection"
assert len(edge_sa) == len(SA), "edge count ≠ state-action count"

# For FPOP we need an explicit SA ordering; reuse the edge-induced ordering
# so positional indexing is shared between the two reward streams.
SA_ORDER = edge_sa           # length 24, same order as bandit_grid.edge_list
N_SA     = len(SA_ORDER)

# Per-position opt mask aligned with SA_ORDER (same positional index used
# for the edge stream fed to EXP3 and the (s,a) stream fed to FPOP).
# bandit_grid's PATHS[0] is down-then-right while fpop_grid's OPT is
# right-then-down. Use FPOP's OPT (right-then-down) as the canonical opt
# for both algos here — scale-matched stream is built around it, and EXP3's
# hindsight comparator (best path on realized losses) doesn't need to know
# which path is "opt" a priori.
IS_OPT_SA = np.array([OPT.get(s) == a for (s, a) in SA_ORDER])     # (N_SA,)
OPT_MASK  = IS_OPT_SA


def shared_streams(seed, T, gap):
    """Return (sto_stream, adv_stream), each shape (T, N_SA), scale-matched
    to the standalones in bandit_grid.py / fpop_grid.py."""
    rng_s = np.random.default_rng(seed)
    sto_stream = (rng_s.random((T, N_SA))
                  < np.where(OPT_MASK, 0.5 + gap / 2, 0.5 - gap / 2)
                  ).astype(float)
    rng_a = np.random.default_rng(seed + 10_000)
    u = rng_a.random((T, N_SA))
    adv_stream = np.clip(u + np.where(OPT_MASK, gap / 2, -gap / 2),
                         0.0, 1.0)
    return sto_stream, adv_stream


def run_seed(seed, gap):
    sto_stream, adv_stream = shared_streams(seed, T, gap)
    e_sto = run_bandit(T=T, delta=gap, gamma=0.077, eta=0.007, beta=0.007,
                       seed=seed, reward_stream=sto_stream)
    e_adv = run_bandit(T=T, delta=gap, gamma=0.077, eta=0.007, beta=0.007,
                       seed=seed, reward_stream=adv_stream)
    f_sto = run_fpop(T=T, eta=0.08, delta=DELTA, slip=0.0, gap=gap,
                     seed=seed, reward_type="adversarial",
                     reward_stream=sto_stream, sa_order=SA_ORDER)
    f_adv = run_fpop(T=T, eta=0.08, delta=DELTA, slip=0.0, gap=gap,
                     seed=seed, reward_type="adversarial",
                     reward_stream=adv_stream, sa_order=SA_ORDER)
    return e_sto, e_adv, f_sto, f_adv


def run_all_seeds(gap, label):
    print(f"  [{label}] gap={gap}, running {SEEDS} seeds × T={T} ...",
          end=" ", flush=True)
    t0 = time.time()
    e_sto_all, e_adv_all, f_sto_all, f_adv_all = [], [], [], []
    for s in range(SEEDS):
        es, ea, fs, fa = run_seed(s, gap)
        e_sto_all.append(es); e_adv_all.append(ea)
        f_sto_all.append(fs); f_adv_all.append(fa)
    print(f"done in {time.time()-t0:.1f}s")
    return (np.array(e_sto_all), np.array(e_adv_all),
            np.array(f_sto_all), np.array(f_adv_all))


# ---------------------------------------------------------------------------
print("=" * 72)
print("  4×4 grid, deterministic transitions: EXP3 vs FPOP (scale-matched)")
print(f"  T={T}, seeds={SEEDS}, slip=0.0, two regimes")
print("=" * 72)

weak   = run_all_seeds(GAP_WEAK,   "weak")
strong = run_all_seeds(GAP_STRONG, "strong")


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
# Rows: weak (top) / strong (bottom). Cols: stochastic (left) / adversarial (right).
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
fig.suptitle("4×4 grid, deterministic transitions, scale-matched streams — "
             f"mean ± std over {SEEDS} seeds, T={T}",
             fontweight="bold", fontsize=12)
fig.tight_layout(rect=(0, 0, 1, 0.97))

out = os.path.join(_here, "figures", "exp3_fpop_regimes.png")
os.makedirs(os.path.dirname(out), exist_ok=True)
fig.savefig(out, dpi=150, bbox_inches="tight")
print(f"\nSaved: {out}")


# ---------------------------------------------------------------------------
# Fig 2: Mechanism figure — v2 design (seed 0)
#   Row 1 (2 panels spanning 4 cols): cumulative path-visit count over t
#   Row 2 (4 panels): EXP3 snapshots of q_e at T/4, T/2, 3T/4, T
#   Row 3 (4 panels): FPOP snapshots of (s,a) visit counts at same t's
# ---------------------------------------------------------------------------
print("\nBuilding mechanism figure v2 (seed 0) ...", end=" ", flush=True)
t0 = time.time()

SEED_VIZ = 0
# Moderate signal for mechanism viz: weak enough that convergence takes
# the full T (visible across the four snapshots), strong enough that there
# IS a best path to converge to (gap=0 would just show random wander).
GAP_VIZ_MECH  = 0.05
stream_viz, _ = shared_streams(SEED_VIZ, T, GAP_VIZ_MECH)
# Asymmetric checkpoints: EXP3 wanders for the full T (semi-bandit needs
# many rounds to aggregate); FPOP locks in within ~1000 rounds (full info
# aggregates fast). Show each algorithm on its own time scale.
CPS_BANDIT = [T // 4, T // 2, 3 * T // 4, T]
CPS_FPOP   = [10, 50, 200, 1000]

_, p_hist, edge_visits_b, chosen_paths_b, snap_b = bandit_history(
    T=T, delta=GAP_VIZ_MECH, gamma=0.077, eta=0.007, beta=0.007,
    seed=SEED_VIZ, reward_stream=stream_viz, checkpoints=CPS_BANDIT)

_, path_hist_f, sa_visits_f, snap_f = fpop_history(
    T=T, eta=0.08, delta=DELTA, slip=0.0, gap=GAP_VIZ_MECH,
    seed=SEED_VIZ, reward_type="adversarial",
    reward_stream=stream_viz, sa_order=SA_ORDER, checkpoints=CPS_FPOP)

# Best-fixed-path-in-hindsight on this seed's realized losses.
losses_viz = 1.0 - stream_viz
cum_losses_all = losses_viz.sum(axis=0)
path_cum_losses = M_grid @ cum_losses_all
best_path_idx = int(np.argmin(path_cum_losses))
best_path_edges = PATHS[best_path_idx]
P_grid = len(PATHS)

# Map FPOP path_hist (tuples of edges) to path index.
path_edge_sets = [frozenset(p) for p in PATHS]
def _path_to_idx(path_edges):
    return path_edge_sets.index(frozenset(path_edges))
fpop_path_idx = np.array([_path_to_idx(p) for p in path_hist_f], dtype=np.int64)

# Cumulative path-visit counts over t for both algorithms (shape (T, P)).
def cum_visits(chosen, P):
    onehot = np.zeros((len(chosen), P), dtype=np.int64)
    onehot[np.arange(len(chosen)), chosen] = 1
    return np.cumsum(onehot, axis=0)

cum_b = cum_visits(chosen_paths_b, P_grid)
cum_f = cum_visits(fpop_path_idx,  P_grid)

# Top-4 paths by final visit count for each algorithm.
TOP_K = 4
top_b = list(np.argsort(-cum_b[-1])[:TOP_K])
top_f = list(np.argsort(-cum_f[-1])[:TOP_K])

fig_m = plt.figure(figsize=(18, 13))
fig_m.suptitle(f"4×4 grid — algorithm mechanism under stochastic stream "
               f"(gap={GAP_VIZ_MECH}, seed {SEED_VIZ})\n"
               f"EXP3 row uses LATE checkpoints (drift); "
               f"FPOP row uses EARLY checkpoints (commitment)",
               fontweight="bold", fontsize=12)

import matplotlib.gridspec as gridspec
gs = gridspec.GridSpec(3, 4, figure=fig_m,
                        height_ratios=[1.2, 1.0, 1.0], hspace=0.35, wspace=0.25)

# Row 1: two wide panels (each spans 2 columns).
ax_r1_l = fig_m.add_subplot(gs[0, 0:2])
ax_r1_r = fig_m.add_subplot(gs[0, 2:4])
cmap_paths = plt.cm.tab10
tt_arr = np.arange(1, T + 1)

def _plot_cum(ax, cum, top, best_idx, title):
    for k in range(P_grid):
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
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(alpha=0.3)

_plot_cum(ax_r1_l, cum_b, top_b, best_path_idx,
          "EXP3: cumulative path-visit count (top-4 coloured)")
_plot_cum(ax_r1_r, cum_f, top_f, best_path_idx,
          "FPOP: cumulative path-visit count (top-4 coloured)")

# Diagnostic: where does the realized best-in-hindsight path rank under EXP3's policy?
print("EXP3 learned-vs-best diagnostic:")
for tc in CPS_BANDIT:
    p_t = p_hist[tc - 1]
    learned_idx = int(np.argmax(p_t))
    rank_best = int((p_t > p_t[best_path_idx]).sum()) + 1
    print(f"  t={tc}: argmax=path#{learned_idx} (p={p_t[learned_idx]:.3f}), "
          f"best-in-hindsight=path#{best_path_idx} "
          f"(p={p_t[best_path_idx]:.3f}, rank={rank_best})")

# Row 2: EXP3 snapshots of q_e at LATE checkpoints (full T scale).
for j, tc in enumerate(CPS_BANDIT):
    ax = fig_m.add_subplot(gs[1, j])
    q_at = snap_b[tc]
    learned_b = PATHS[int(np.argmax(p_hist[tc - 1]))]
    draw_grid_viz(ax, edge_list, q_at.astype(float),
                  learned_edges=learned_b, true_opt_edges=best_path_edges,
                  n=4, title=f"EXP3  t={tc}  (edge marginal $q_e$)",
                  cbar_label="$q_e$")

# Row 3: FPOP snapshots at EARLY checkpoints (catches commitment phase).
for j, tc in enumerate(CPS_FPOP):
    ax = fig_m.add_subplot(gs[2, j])
    visits_at = snap_f[tc].astype(float)
    vmax = max(visits_at.max(), 1.0)
    learned_f = PATHS[int(np.bincount(fpop_path_idx[:tc]).argmax())]
    draw_grid_viz(ax, edge_list, visits_at / vmax,
                  learned_edges=learned_f, true_opt_edges=best_path_edges,
                  n=4, title=f"FPOP  t={tc}  (visit count / max)",
                  cbar_label="visits (norm.)")

out_m = os.path.join(_here, "figures", "grid_mechanism.png")
fig_m.savefig(out_m, dpi=150, bbox_inches="tight")
print(f"{time.time()-t0:.0f}s\nSaved: {out_m}")
