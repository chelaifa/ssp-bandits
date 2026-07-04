"""
compare_parallel.py — Fair EXP3 vs FPOP comparison on the parallel-paths DAG.

Mirrors grid/compare_exp3_fpop.py structure: two regimes (weak vs strong
signal) × two stream types (stochastic vs adversarial), four curves per
panel.

  - Deterministic transitions (slip = 0).
  - Two scale-matched loss streams per seed:
      * stochastic:  Bernoulli losses per (k,d), opt-path edges have lower mean
      * adversarial: U[0,1] per (k,d), shifted ±gap/2 on opt vs non-opt
  - Comparator: best fixed path in hindsight on the realised stream
    (computed natively by both run functions).

On parallel paths there is *no* DP decomposition advantage (single decision
at S), so this experiment isolates the feedback-model effect: EXP3 sees only
losses on the chosen path's L edges; FPOP sees losses on all K*L edges.

Outputs:
  parallel_regimes_K{K}.png      — main 2-panel figure (weak vs strong)
  parallel_K_sweep.png            — strong-regime K sweep, both algos
  parallel_transitions_K{K_viz}.png — convergence snapshots (strong, stoch)
  + printed summary table
"""
import sys, os, time
import numpy as np

_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_root, "parallel"))

_here = os.path.dirname(os.path.abspath(__file__))
_figdir = os.path.join(_here, "figures")
os.makedirs(_figdir, exist_ok=True)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from bandit_parallel import run_bandit, make_parallel
from fpop_parallel   import run_fpop, build_ssp

# ---------------------------------------------------------------------------
T          = 5000
SEEDS      = 10
K_MAIN     = 20
L          = 6
GAP_WEAK   = 0.0
GAP_STRONG = 0.25
Ks_SWEEP   = [5, 10, 20, 40]

COL_EXP3_STO = "#c0392b"   # EXP3 stochastic (dark red)
COL_EXP3_ADV = "#e74c3c"   # EXP3 adversarial (red)
COL_FPOP_STO = "#1f6391"   # FPOP stochastic (dark blue)
COL_FPOP_ADV = "#3498db"   # FPOP adversarial (blue)


# ---------------------------------------------------------------------------
# Canonical stream column ordering = bandit edge order: col i = k*L + d.
# FPOP's SA ordering is depth-then-path; build a permutation so the same
# stream column index represents the same edge for both algorithms.
# ---------------------------------------------------------------------------
def build_fpop_perm(K, L):
    ssp = build_ssp(K, L)
    SA = ssp['SA']
    perm = np.empty(len(SA), dtype=np.int64)
    for fpop_col, (s, a) in enumerate(SA):
        if s == "S":
            k, d = a, 0
        else:
            inner = s.split("(")[1].rstrip(")")
            kstr, dstr = inner.split(",")
            k, d = int(kstr), int(dstr)
            assert a == 0
        canonical = k * L + d
        perm[fpop_col] = canonical
    return perm


_fpop_perm_cache = {}
def fpop_perm(K, L):
    if (K, L) not in _fpop_perm_cache:
        _fpop_perm_cache[(K, L)] = build_fpop_perm(K, L)
    return _fpop_perm_cache[(K, L)]


# ---------------------------------------------------------------------------
# Scale-matched stream construction (path 0 is the designated optimal path).
# Stream is in LOSS space: opt-path edges have *lower* mean.
# ---------------------------------------------------------------------------
def shared_streams(seed, T, K, L, gap):
    """Return (sto_stream, adv_stream), each shape (T, K*L)."""
    opt_mask = (np.arange(K * L) // L) == 0   # first L cols are path 0's edges
    rng_s = np.random.default_rng(seed)
    sto_stream = (rng_s.random((T, K * L))
                  < np.where(opt_mask, 0.5 - gap / 2, 0.5 + gap / 2)
                  ).astype(float)
    rng_a = np.random.default_rng(seed + 10_000)
    u = rng_a.random((T, K * L))
    adv_stream = np.clip(u + np.where(opt_mask, -gap / 2, gap / 2),
                         0.0, 1.0)
    return sto_stream, adv_stream


def run_seed(seed, K, gap):
    sto_stream, adv_stream = shared_streams(seed, T, K, L, gap)
    perm = fpop_perm(K, L)
    e_sto = run_bandit(K=K, L=L, T=T, delta=gap, seed=seed,
                       mode="path", loss_stream=sto_stream)
    e_adv = run_bandit(K=K, L=L, T=T, delta=gap, seed=seed,
                       mode="path", loss_stream=adv_stream)
    f_sto = run_fpop(K=K, L=L, T=T, delta=gap, slip=0.0, seed=seed,
                     loss_stream=sto_stream[:, perm])
    f_adv = run_fpop(K=K, L=L, T=T, delta=gap, slip=0.0, seed=seed,
                     loss_stream=adv_stream[:, perm])
    return e_sto, e_adv, f_sto, f_adv


def run_all_seeds(K, gap, label):
    print(f"  [{label}] K={K}, gap={gap}, {SEEDS} seeds × T={T} ...",
          end=" ", flush=True)
    t0 = time.time()
    es, ea, fs, fa = [], [], [], []
    for s in range(SEEDS):
        a, b, c, d = run_seed(s, K, gap)
        es.append(a); ea.append(b); fs.append(c); fa.append(d)
    print(f"done in {time.time()-t0:.1f}s")
    return (np.array(es), np.array(ea), np.array(fs), np.array(fa))


# ---------------------------------------------------------------------------
print("=" * 72)
print("  Parallel-paths DAG: EXP3 vs FPOP (scale-matched, full-info FPOP)")
print(f"  T={T}, seeds={SEEDS}, K={K_MAIN}, L={L}, two regimes")
print("=" * 72)

weak   = run_all_seeds(K_MAIN, GAP_WEAK,   "weak")
strong = run_all_seeds(K_MAIN, GAP_STRONG, "strong")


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
fig.suptitle(f"Parallel paths (K={K_MAIN}, L={L}, 1 MDP decision), "
             f"deterministic transitions — mean ± std over {SEEDS} seeds, T={T}",
             fontweight="bold", fontsize=12)
fig.tight_layout(rect=(0, 0, 1, 0.97))
out_main = os.path.join(_figdir, f"parallel_regimes_K{K_MAIN}.png")
fig.savefig(out_main, dpi=150, bbox_inches="tight")
print(f"\nSaved: {out_main}")


# ---------------------------------------------------------------------------
# K sweep — strong-signal regime (where the algos differ most)
# ---------------------------------------------------------------------------
print("\n[K sweep, strong regime, adv stream] ...", end=" ", flush=True)
t0 = time.time()

sweep_band = {}; sweep_fpop = {}
for K in Ks_SWEEP:
    es_all, ea_all, fs_all, fa_all = run_all_seeds(K, GAP_STRONG, f"K={K}")
    sweep_band[K] = (ea_all.mean(0), ea_all.std(0))
    sweep_fpop[K] = (fa_all.mean(0), fa_all.std(0))

fig2, (ax2a, ax2b) = plt.subplots(1, 2, figsize=(14, 5))
COLS = ["#e74c3c", "#3498db", "#2ecc71", "#9b59b6"]
for K, col in zip(Ks_SWEEP, COLS):
    bm, bsd = sweep_band[K]; fm, fsd = sweep_fpop[K]
    ax2a.plot(x, bm, color=col, lw=1.5, label=f"K={K}")
    ax2a.fill_between(x, bm - bsd, bm + bsd, color=col, alpha=0.08)
    ax2b.plot(x, fm, color=col, lw=1.5, label=f"K={K}")
    ax2b.fill_between(x, fm - fsd, fm + fsd, color=col, alpha=0.08)
ax2a.set_title(f"EXP3 path-bandit (semi-bandit, gap={GAP_STRONG} adv stream)")
ax2b.set_title(f"FPOP (full info, gap={GAP_STRONG} adv stream)")
for ax in [ax2a, ax2b]:
    ax.set_xlabel("Round t"); ax.set_ylabel("Cumulative regret")
    ax.legend(fontsize=9); ax.grid(alpha=0.3)
fig2.suptitle(f"Parallel paths — K sweep at strong signal (L={L})",
              fontweight="bold", fontsize=12)
fig2.tight_layout(rect=(0, 0, 1, 0.96))
fig2.savefig(os.path.join(_figdir, "parallel_K_sweep.png"),
              dpi=150, bbox_inches="tight")
print(f"{time.time()-t0:.0f}s")


# ---------------------------------------------------------------------------
# Summary table
# ---------------------------------------------------------------------------
print("\n" + "=" * 88)
print(f"{'K':>4}  {'EXP3 stoch':>14} {'EXP3 adv':>14} "
      f"{'FPOP stoch':>14} {'FPOP adv':>14}")
print("-" * 88)
for K in Ks_SWEEP:
    fm_a, fsd_a = sweep_fpop[K]
    bm_a, bsd_a = sweep_band[K]
    print(f"{K:>4}  {'-':>14} {bm_a[-1]:>10.1f}±{bsd_a[-1]:<3.1f} "
          f"{'-':>14} {fm_a[-1]:>10.1f}±{fsd_a[-1]:<3.1f}")
print("=" * 88)
print("Single decision at S → no DP decomposition advantage.")
print("Remaining gap = pure feedback-model effect (EXP3 semi-bandit vs FPOP full info).")


# ---------------------------------------------------------------------------
# Mechanism figure — moderate-signal stochastic stream, K=6 for visibility
# ---------------------------------------------------------------------------
GAP_VIZ_MECH = 0.05
print(f"\n[Mechanism figure, K=6, gap={GAP_VIZ_MECH} stoch] ...",
      end=" ", flush=True)
t0 = time.time()

sys.path.insert(0, os.path.join(_root, "comparisons"))
from graph_viz import draw_parallel
from bandit_parallel import run_with_snapshots as bandit_snap_par
from fpop_parallel    import run_with_snapshots as fpop_snap_par

K_VIZ = 6
# Asymmetric checkpoints: EXP3 wanders for the full T (semi-bandit needs
# many rounds to aggregate); FPOP locks in within ~1000 rounds (full info
# aggregates fast). Show each algorithm on its own time scale.
cps_bandit = [T // 4, T // 2, 3 * T // 4, T]
cps_fpop   = [10, 50, 200, 1000]
b_snaps, _ = bandit_snap_par(K=K_VIZ, L=L, T=T, delta=GAP_VIZ_MECH, seed=0,
                              loss_type="stochastic",
                              checkpoints=cps_bandit)
f_snaps, _ = fpop_snap_par(K=K_VIZ, L=L, T=T, delta=GAP_VIZ_MECH, seed=0,
                            loss_type="stochastic",
                            checkpoints=cps_fpop)

fig3, axes3 = plt.subplots(2, 4, figsize=(18, 7.5))
fig3.suptitle(f"Parallel paths (K={K_VIZ}, L={L}, gap={GAP_VIZ_MECH} stoch): "
              "algorithm transitions\n"
              "Top = EXP3 (edge marginals $q_e$, late checkpoints) | "
              "Bottom = FPOP (visit freq., early checkpoints)\n"
              "Gold = learned path, Blue = true optimum",
              fontweight="bold", fontsize=11)
for col, cp in enumerate(cps_bandit):
    sb = b_snaps[cp]
    draw_parallel(axes3[0, col], sb['edge_list'], sb['edge_vals'],
                   sb['learned_edges'], sb['true_opt_edges'],
                   K=sb['K'], L=sb['L'],
                   title=f"EXP3, t={cp}", cbar_label="$q_e$")
for col, cp in enumerate(cps_fpop):
    sf = f_snaps[cp]
    draw_parallel(axes3[1, col], sf['edge_list'], sf['edge_vals'],
                   sf['learned_edges'], sf['true_opt_edges'],
                   K=sf['K'], L=sf['L'],
                   title=f"FPOP, t={cp}", cbar_label="visits")
fig3.tight_layout(rect=(0, 0, 1, 0.93))
fig3.savefig(os.path.join(_figdir, f"parallel_transitions_K{K_VIZ}.png"),
              dpi=150, bbox_inches="tight")
print(f"{time.time()-t0:.0f}s")

print("\nSaved:")
print(f"  {out_main}")
print(f"  {os.path.join(_figdir, 'parallel_K_sweep.png')}")
print(f"  {os.path.join(_figdir, f'parallel_transitions_K{K_VIZ}.png')}")
print("\nDone.")
