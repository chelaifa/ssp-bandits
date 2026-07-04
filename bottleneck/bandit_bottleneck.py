"""
Bandit (EXP3-style, semi-bandit feedback) on the BOTTLENECK DAG.

Graph structure (W = fan-out width):
    Layer 0: source S
    Layer 1: W nodes A_1,...,A_W   (S -> A_i)
    Layer 2: bottleneck B           (A_i -> B for all i)
    Layer 3: W nodes C_1,...,C_W   (B -> C_j)
    Layer 4: sink T                 (C_j -> T)

Total paths: W^2   (pick A_i then C_j)
Total edges: 2W + 2(W-1) ... actually 4W edges:
    W edges S->A_i, W edges A_i->B, W edges B->C_j, W edges C_j->T
    -> 4W edges total, each path has length 4.

The "MDP-equivalent" problem has only 2 real decisions (at S, at B),
so DP decomposition offers little advantage over path-level EXP3.

Loss model (matches script.py):
    one path is designated optimal; all 4 of its edges have mean 0.
    all other edges have mean delta = 0.25.
    losses are Bernoulli.
"""
import math
from collections import defaultdict
import numpy as np


# ---------------------------------------------------------------------------
# Graph builder
# ---------------------------------------------------------------------------

def make_bottleneck(W):
    """Return edge_list, source, sink, node_list for a bottleneck DAG of width W."""
    S  = ("S",)
    B  = ("B",)
    Tk = ("T",)
    A  = [("A", i) for i in range(W)]
    C  = [("C", j) for j in range(W)]

    edges = []
    for i in range(W): edges.append((S,      A[i]))
    for i in range(W): edges.append((A[i],   B))
    for j in range(W): edges.append((B,      C[j]))
    for j in range(W): edges.append((C[j],   Tk))
    nodes = [S] + A + [B] + C + [Tk]
    return edges, S, Tk, nodes


def all_paths(edges, src, snk):
    out = defaultdict(list)
    for u, v in edges: out[u].append(v)
    paths, stack = [], [(src, [])]
    while stack:
        u, p = stack.pop()
        if u == snk:
            paths.append(p)
            continue
        for v in out[u]:
            stack.append((v, p + [(u, v)]))
    return paths


# ---------------------------------------------------------------------------
# Core algorithm (EXP3-style semi-bandit, same structure as script.py)
# ---------------------------------------------------------------------------

def make_problem(W):
    edge_list, SRC, SNK, _ = make_bottleneck(W)
    PATHS = all_paths(edge_list, SRC, SNK)
    P = len(PATHS)             # W^2
    E = len(edge_list)         # 4W
    M = np.zeros((P, E))
    edge_idx = {e: i for i, e in enumerate(edge_list)}
    for j, path in enumerate(PATHS):
        for e in path:
            M[j, edge_idx[e]] = 1.0
    COUNT_E = M.sum(axis=0)
    return dict(edge_list=edge_list, SRC=SRC, SNK=SNK,
                PATHS=PATHS, P=P, E=E, M=M, COUNT_E=COUNT_E)


def default_hypers(W, T):
    """Hyperparameters scaled with problem size.

    Tuned via grid search. For the bottleneck DAG with W=3..6 and T=5000,
    eta ~ 0.015, gamma ~ 0.10, beta ~ 0.007 gives the best performance.
    """
    P = W * W
    E = 4 * W
    K = 4  # path length
    eta = 0.015
    gamma = 0.10
    beta = 0.007
    return dict(eta=eta, gamma=gamma, beta=beta)


def run_bandit(W=4, T=5000, delta=0.25, seed=0,
               hypers=None, losses_stream=None):
    """EXP3-style combinatorial bandit with semi-bandit feedback on bottleneck DAG.

    If losses_stream is provided, it must have shape (T, E); those
    losses are used instead of drawing fresh ones (used to couple RNG
    with the MDP implementation for a clean comparison).
    Returns: regret array of shape (T,), and the chosen optimal path index.
    """
    prob = make_problem(W)
    P, E = prob['P'], prob['E']
    M = prob['M']; COUNT_E = prob['COUNT_E']

    if hypers is None: hypers = default_hypers(W, T)
    eta, gamma, beta = hypers['eta'], hypers['gamma'], hypers['beta']

    rng = np.random.default_rng(seed)

    # Fixed optimal path = path 0 (first fan-out + first fan-in).
    # When losses_stream is supplied the comparator becomes best fixed path
    # in hindsight on the realised stream (matches the grid's fair setup).
    opt_idx  = 0
    opt_mask = M[opt_idx]
    use_hindsight = losses_stream is not None
    cum_losses_vec = np.zeros(E) if use_hindsight else None

    log_w = np.zeros(P)
    cum_alg = 0.0; cum_opt = 0.0
    regret = np.zeros(T)

    for tt in range(1, T + 1):
        # Step (a): sample path
        lw    = log_w - log_w.max()
        w_bar = np.exp(lw); W_bar = w_bar.sum()
        p     = (1 - gamma) * (w_bar / W_bar) + gamma / P
        p    /= p.sum()
        ic    = rng.choice(P, p=p)
        cm    = M[ic]

        # Step (b): edge marginals q_e
        q = (1 - gamma) * ((M.T @ w_bar) / W_bar) + gamma * (COUNT_E / P)

        # Loss draw
        if losses_stream is not None:
            losses = losses_stream[tt - 1]
        else:
            mu = np.where(opt_mask, 0.0, delta)
            losses = (rng.random(E) < mu).astype(float)

        # Step (c): importance-weighted gain estimator
        # gprime_e = (1 - loss_e + beta) / q_e  if e on chosen path, else beta/q_e
        gprime = np.where(cm,
                          (1.0 - losses + beta) / np.maximum(q, 1e-12),
                          beta / np.maximum(q, 1e-12))

        # Step (d): update log-weights over paths
        log_w += eta * (M @ gprime)

        cum_alg += cm @ losses
        if use_hindsight:
            cum_losses_vec += losses
            cum_opt = (M @ cum_losses_vec).min()
        else:
            cum_opt += opt_mask @ losses
        regret[tt - 1] = cum_alg - cum_opt

    return regret, opt_idx


def run_with_history(W=4, T=5000, delta=0.25, seed=0,
                     hypers=None, losses_stream=None, checkpoints=None):
    """Same as run_bandit but returns (regret, p_history, edge_visits, chosen_paths, snapshots).

    snapshots: {t: q_e (shape E)} at each checkpoint round (empty if None).
    """
    prob = make_problem(W)
    P, E = prob['P'], prob['E']
    M = prob['M']; COUNT_E = prob['COUNT_E']

    if hypers is None: hypers = default_hypers(W, T)
    eta, gamma, beta = hypers['eta'], hypers['gamma'], hypers['beta']

    rng = np.random.default_rng(seed)
    opt_idx = 0
    opt_mask = M[opt_idx]
    use_hindsight = losses_stream is not None
    cum_losses_vec = np.zeros(E) if use_hindsight else None

    log_w = np.zeros(P)
    cum_alg = 0.0; cum_opt = 0.0
    regret = np.zeros(T)
    p_history = np.zeros((T, P))
    edge_visits = np.zeros(E, dtype=np.int64)
    chosen_paths = np.zeros(T, dtype=np.int64)

    cp_set = set(int(c) for c in checkpoints) if checkpoints else set()
    snapshots = {}

    for tt in range(1, T + 1):
        lw = log_w - log_w.max()
        w_bar = np.exp(lw); W_bar = w_bar.sum()
        p = (1 - gamma) * (w_bar / W_bar) + gamma / P
        p /= p.sum()
        ic = rng.choice(P, p=p)
        cm = M[ic]
        q = (1 - gamma) * ((M.T @ w_bar) / W_bar) + gamma * (COUNT_E / P)

        if losses_stream is not None:
            losses = losses_stream[tt - 1]
        else:
            mu = np.where(opt_mask, 0.0, delta)
            losses = (rng.random(E) < mu).astype(float)

        gprime = np.where(cm,
                          (1.0 - losses + beta) / np.maximum(q, 1e-12),
                          beta / np.maximum(q, 1e-12))
        log_w += eta * (M @ gprime)

        cum_alg += cm @ losses
        if use_hindsight:
            cum_losses_vec += losses
            cum_opt = (M @ cum_losses_vec).min()
        else:
            cum_opt += opt_mask @ losses
        regret[tt - 1] = cum_alg - cum_opt

        p_history[tt - 1] = p
        chosen_paths[tt - 1] = ic
        edge_visits += cm.astype(np.int64)

        if tt in cp_set:
            snapshots[tt] = q.copy()

    return regret, p_history, edge_visits, chosen_paths, snapshots


def run_with_snapshots(W=4, T=5000, delta=0.25, seed=0, hypers=None,
                        checkpoints=None):
    """Return snapshots of (q_e, learned_path, true_opt_path) at checkpoints."""
    if checkpoints is None:
        checkpoints = [max(1, T // 4), max(1, T // 2), max(1, 3 * T // 4), T]
    checkpoints = sorted(set(int(c) for c in checkpoints))
    cp_set = set(checkpoints)

    prob = make_problem(W)
    P, E = prob['P'], prob['E']
    M = prob['M']; COUNT_E = prob['COUNT_E']
    edge_list = prob['edge_list']; PATHS = prob['PATHS']

    if hypers is None: hypers = default_hypers(W, T)
    eta, gamma, beta = hypers['eta'], hypers['gamma'], hypers['beta']

    rng = np.random.default_rng(seed)
    opt_idx = 0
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
            snapshots[tt] = dict(edge_list=list(edge_list),
                                  edge_vals=q.copy(),
                                  learned_edges=list(learned),
                                  true_opt_edges=list(PATHS[opt_idx]),
                                  W=W)

    return snapshots, checkpoints


