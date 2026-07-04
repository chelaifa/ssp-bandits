import math
from collections import defaultdict
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable


# ---------------------------------------------------------------------------
# Graph: 4×4 node grid DAG (right/up edges only)
# Source = (0,0), sink = (3,3) → 20 paths, 24 edges, path length K=6
# ---------------------------------------------------------------------------

def make_grid(n=4):
    edges = []
    for r in range(n):
        for c in range(n):
            if c + 1 < n: edges.append(((r, c), (r, c + 1)))
            if r + 1 < n: edges.append(((r, c), (r + 1, c)))
    return edges, (0, 0), (n - 1, n - 1)


def all_paths(edge_list, s, t):
    out = defaultdict(list)
    for u, v in edge_list: out[u].append(v)
    paths, stack = [], [(s, [])]
    while stack:
        u, p = stack.pop()
        if u == t: paths.append(p); continue
        for v in out[u]: stack.append((v, p + [(u, v)]))
    return paths


edge_list, SRC, SNK = make_grid(4)
PATHS    = all_paths(edge_list, SRC, SNK)
P        = len(PATHS)   # 20
E        = len(edge_list)  # 24

# M[j, e] = 1 if edge e is on path j
M       = np.zeros((P, E))
for j, ps in enumerate([set(p) for p in PATHS]):
    for ei, e in enumerate(edge_list):
        if e in ps: M[j, ei] = 1.0

COUNT_E = M.sum(axis=0)  # how many paths use each edge


# ---------------------------------------------------------------------------
# Core algorithm
# opt_idx : index into PATHS of the true optimal path for this run.
#           Each seed draws this randomly, so different runs have different
#           ground-truth optima — the algorithm has to discover which one.
# ---------------------------------------------------------------------------

def run(T=5000, delta=0.25, gamma=0.077, eta=0.007, beta=0.007,
        seed=0, switching=False, reward_stream=None, opt_idx=None,
        mu_stream=None, opt_indicator=None):

    rng = np.random.default_rng(seed)

    # Loop 1 — fix the optimal path (random per seed unless caller pins it).
    if opt_idx is None:
        opt_idx = int(rng.integers(0, P))
    opt_mask = M[opt_idx]

    # μ-stream comparator: if caller supplies the per-round expected per-edge
    # rewards plus the OPT-path indicator, regret is computed against the
    # OPT path's *expected* return — always ≥ 0 and directly comparable to
    # FPOP's μ-stream regret regardless of slip.
    use_mu = mu_stream is not None and opt_indicator is not None
    if use_mu:
        opt_indicator = np.asarray(opt_indicator, dtype=float)

    log_w = np.zeros(P)
    base = 200; dur = base; switch_at = dur; mode = 0
    cum_alg = 0.0; cum_opt = 0.0
    cum_alg_mu = 0.0; cum_opt_mu = 0.0
    cum_losses_vec = np.zeros(E)
    regret = np.zeros(T)

    for tt in range(1, T + 1):

        if switching and tt > switch_at:
            mode = 1 - mode
            dur  = int(math.ceil(dur * 1.6))
            switch_at += dur

        # Step (a)
        lw    = log_w - log_w.max()
        w_bar = np.exp(lw); W_bar = w_bar.sum()
        p     = (1 - gamma) * (w_bar / W_bar) + gamma / P
        p    /= p.sum()
        ic    = rng.choice(P, p=p)
        cm    = M[ic]

        # Step (b)
        q = (1 - gamma) * ((M.T @ w_bar) / W_bar) + gamma * (COUNT_E / P)

        # Loop 2 — losses follow Tsallis-INF Section 8 structure.
        # The SAME path is optimal in both modes (just at different absolute levels):
        #   Mode 0: opt edges ~ Bernoulli(0),     other edges ~ Bernoulli(delta)
        #   Mode 1: opt edges ~ Bernoulli(1-delta), other edges ~ Bernoulli(1)
        # This keeps regret non-negative since the comparator never becomes suboptimal.
        if reward_stream is not None:
            # Caller-supplied Bernoulli *rewards* per edge; convert to losses.
            losses = 1.0 - reward_stream[tt - 1]
        else:
            if mode == 0:
                mu = np.where(opt_mask, 0.0, delta)
            else:
                mu = np.where(opt_mask, 1.0 - delta, 1.0)
            losses = (rng.random(E) < mu).astype(float)

        # Step (c)
        gprime = np.where(cm,
                          (1.0 - losses + beta) / np.maximum(q, 1e-12),
                          beta / np.maximum(q, 1e-12))

        # Step (d)
        log_w += eta * (M @ gprime)

        # Regret — always compare against the fixed optimal path.
        cum_alg += cm @ losses
        if use_mu:
            mu_t = mu_stream[tt - 1]
            cum_alg_mu += cm @ mu_t
            cum_opt_mu += opt_indicator @ mu_t
            regret[tt - 1] = cum_opt_mu - cum_alg_mu
        elif reward_stream is not None:
            # Best fixed path in hindsight on the realized stream
            # (matches FPOP's exact_dp comparator under deterministic transitions).
            cum_losses_vec += losses
            cum_opt = (M @ cum_losses_vec).min()
            regret[tt - 1] = cum_alg - cum_opt
        else:
            cum_opt += opt_mask @ losses
            regret[tt - 1] = cum_alg - cum_opt

    return regret


def run_with_history(T=2000, delta=0.25, gamma=0.077, eta=0.007, beta=0.007,
                     seed=0, reward_stream=None, checkpoints=None):
    """Run EXP3 and return (regret, p_history, edge_visits, chosen_paths, snapshots).

    - p_history: (T, P) — the path sampling distribution each round.
    - edge_visits: (E,) — cumulative edge visit counts at the end.
    - chosen_paths: (T,) — which path index was sampled each round.
    - snapshots: {t: q_e (shape E)} at each checkpoint round (empty if None).
    """
    rng = np.random.default_rng(seed)
    opt_idx = int(rng.integers(0, P))
    opt_mask = M[opt_idx]

    cp_set = set(int(c) for c in checkpoints) if checkpoints else set()
    snapshots = {}

    log_w = np.zeros(P)
    cum_alg = 0.0
    cum_losses_vec = np.zeros(E)
    regret = np.zeros(T)
    p_history = np.zeros((T, P))
    edge_visits = np.zeros(E, dtype=np.int64)
    chosen_paths = np.zeros(T, dtype=np.int64)

    for tt in range(1, T + 1):
        lw = log_w - log_w.max()
        w_bar = np.exp(lw); W_bar = w_bar.sum()
        p = (1 - gamma) * (w_bar / W_bar) + gamma / P
        p /= p.sum()
        ic = rng.choice(P, p=p)
        cm = M[ic]
        q = (1 - gamma) * ((M.T @ w_bar) / W_bar) + gamma * (COUNT_E / P)

        if reward_stream is not None:
            losses = 1.0 - reward_stream[tt - 1]
        else:
            mu = np.where(opt_mask, 0.0, delta)
            losses = (rng.random(E) < mu).astype(float)

        gprime = np.where(cm,
                          (1.0 - losses + beta) / np.maximum(q, 1e-12),
                          beta / np.maximum(q, 1e-12))
        log_w += eta * (M @ gprime)

        cum_alg += cm @ losses
        if reward_stream is not None:
            cum_losses_vec += losses
            cum_opt = (M @ cum_losses_vec).min()
        else:
            cum_losses_vec += losses
            cum_opt = opt_mask @ cum_losses_vec
        regret[tt - 1] = cum_alg - cum_opt

        p_history[tt - 1] = p
        chosen_paths[tt - 1] = ic
        edge_visits += cm.astype(np.int64)

        if tt in cp_set:
            snapshots[tt] = q.copy()

    return regret, p_history, edge_visits, chosen_paths, snapshots


def run_with_final_q(T=5000, delta=0.25, gamma=0.077, eta=0.007, beta=0.007, seed=0):
    """Same as run() but also returns final q_e and the true optimal path."""
    rng      = np.random.default_rng(seed)
    opt_idx  = int(rng.integers(0, P))
    opt_mask = M[opt_idx]

    log_w = np.zeros(P)

    for tt in range(1, T + 1):
        lw     = log_w - log_w.max()
        w_bar  = np.exp(lw); W_bar = w_bar.sum()
        p      = (1 - gamma) * (w_bar / W_bar) + gamma / P
        p     /= p.sum()
        ic     = rng.choice(P, p=p)
        cm     = M[ic]
        q      = (1 - gamma) * ((M.T @ w_bar) / W_bar) + gamma * (COUNT_E / P)
        mu     = np.where(opt_mask, 0.0, delta)
        losses = (rng.random(E) < mu).astype(float)
        gprime = np.where(cm,
                          (1.0 - losses + beta) / np.maximum(q, 1e-12),
                          beta / np.maximum(q, 1e-12))
        log_w += eta * (M @ gprime)

    lw      = log_w - log_w.max()
    w_bar   = np.exp(lw); W_bar = w_bar.sum()
    p_final = (1 - gamma) * (w_bar / W_bar) + gamma / P
    p_final /= p_final.sum()
    q_final  = (1 - gamma) * ((M.T @ w_bar) / W_bar) + gamma * (COUNT_E / P)

    learned_path = PATHS[np.argmax(p_final)]
    true_opt_path = PATHS[opt_idx]
    return q_final, learned_path, true_opt_path


def run_with_snapshots(T=5000, delta=0.25, gamma=0.077, eta=0.007, beta=0.007,
                        seed=0, checkpoints=None):
    """Return snapshots of (q_e, learned_path, true_opt_path) at each
    checkpoint step. `checkpoints` is an iterable of 1-indexed step numbers;
    default is [T/4, T/2, 3T/4, T]."""
    if checkpoints is None:
        checkpoints = [max(1, T // 4), max(1, T // 2), max(1, 3 * T // 4), T]
    checkpoints = sorted(set(int(c) for c in checkpoints))
    cp_set = set(checkpoints)

    rng = np.random.default_rng(seed)
    opt_idx = int(rng.integers(0, P))
    opt_mask = M[opt_idx]
    log_w = np.zeros(P)
    snapshots = {}

    for tt in range(1, T + 1):
        lw = log_w - log_w.max()
        w_bar = np.exp(lw); W_bar = w_bar.sum()
        p = (1 - gamma) * (w_bar / W_bar) + gamma / P
        p /= p.sum()
        ic = rng.choice(P, p=p)
        cm = M[ic]
        q = (1 - gamma) * ((M.T @ w_bar) / W_bar) + gamma * (COUNT_E / P)
        mu = np.where(opt_mask, 0.0, delta)
        losses = (rng.random(E) < mu).astype(float)
        gprime = np.where(cm,
                          (1.0 - losses + beta) / np.maximum(q, 1e-12),
                          beta / np.maximum(q, 1e-12))
        log_w += eta * (M @ gprime)

        if tt in cp_set:
            learned = PATHS[int(np.argmax(p))]
            snapshots[tt] = dict(q=q.copy(), learned_path=learned,
                                  true_opt_path=PATHS[opt_idx],
                                  edge_list=edge_list)

    return snapshots, checkpoints


# ---------------------------------------------------------------------------
# Draw grid: q_e as edge colour, learned path in gold, true optimum in blue
# ---------------------------------------------------------------------------

def draw_grid(ax, q_vals, learned_path, true_opt_path, title):
    learned_edges  = set(learned_path)
    true_opt_edges = set(true_opt_path) if true_opt_path is not None else set()

    cmap = plt.cm.RdYlGn
    norm = Normalize(vmin=0, vmax=1)

    for ei, (u, v) in enumerate(edge_list):
        r1, c1 = u; r2, c2 = v
        x1, y1 = c1, r1; x2, y2 = c2, r2
        q     = float(q_vals[ei])
        color = cmap(norm(q))
        lw    = 1.5 + 6 * q

        # True optimal path: blue halo
        if (u, v) in true_opt_edges:
            ax.plot([x1, x2], [y1, y2], color="#3498db",
                    lw=lw + 6, solid_capstyle="round", zorder=1, alpha=0.5)
        # Learned best path: gold halo
        if (u, v) in learned_edges:
            ax.plot([x1, x2], [y1, y2], color="gold",
                    lw=lw + 3, solid_capstyle="round", zorder=2, alpha=0.8)

        ax.plot([x1, x2], [y1, y2], color=color,
                lw=lw, solid_capstyle="round", zorder=3)

        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        dx, dy = (0, 0.16) if r1 == r2 else (0.16, 0)
        ax.text(mx + dx, my + dy, f"{q:.2f}", fontsize=7,
                ha="center", va="center", zorder=5,
                bbox=dict(boxstyle="round,pad=0.1", facecolor="white",
                          alpha=0.8, edgecolor="none"))

    for r in range(4):
        for c in range(4):
            col = "#2ecc71" if (r, c) == SRC else \
                  "#e74c3c" if (r, c) == SNK else "steelblue"
            ax.plot(c, r, "o", color=col, ms=10, zorder=6)

    ax.text(-0.35, 0, "u", fontsize=12, fontweight="bold", va="center", ha="right")
    ax.text(3.35,  3, "v", fontsize=12, fontweight="bold", va="center", ha="left")

    # Legend patches
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], color="gold",    lw=4, label="Learned path"),
        Line2D([0], [0], color="#3498db", lw=4, alpha=0.6, label="True optimum"),
    ]
    ax.legend(handles=legend_elements, fontsize=7, loc="lower right")

    sm = ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    plt.colorbar(sm, ax=ax, label="$q_e$", shrink=0.75)
    ax.set_xlim(-0.6, 3.6); ax.set_ylim(-0.6, 3.6)
    ax.set_aspect("equal"); ax.axis("off")
    ax.set_title(title, fontsize=9)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def avg_regret(seeds=30, **kwargs):
    all_r = np.array([run(seed=i, **kwargs) for i in range(seeds)])
    return all_r.mean(0), all_r.std(0)


def avg_q(seeds=10, **kwargs):
    """
    Average q_e over seeds (each has a different random optimal path).
    Also returns the learned and true-optimal paths for seed 0 as examples.
    """
    results = [run_with_final_q(seed=i, **kwargs) for i in range(seeds)]
    q_avg        = np.mean([r[0] for r in results], axis=0)
    learned_path = results[0][1]   # seed 0 example
    true_opt     = results[0][2]   # seed 0 true optimum
    return q_avg, learned_path, true_opt
