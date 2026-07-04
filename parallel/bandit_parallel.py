"""
Bandit (EXP3-style, semi-bandit feedback) on PARALLEL-PATHS DAG.

Graph (K paths, L edges each):
    S ──edge──> N(k,1) ──edge──> N(k,2) ──...──> N(k,L-1) ──edge──> T
    for k = 0, 1, ..., K-1

No node is shared between paths (except S and T).
Total edges: K*L.  Total paths: K.  Path length: L.
MDP has 1 decision point (at S), so DP gives zero decomposition advantage.

Loss model: Bernoulli on edges.
    Path 0 is optimal: its L edges have mean 0.
    All other edges have mean delta.
    Expected per-round regret of a suboptimal path = L * delta.

Semi-bandit feedback: observe losses only on the L edges of the chosen path.
Regret: cum_loss(algorithm) - cum_loss(optimal path).
"""
import math
import numpy as np


# ---------------------------------------------------------------------------
# Graph builder
# ---------------------------------------------------------------------------

def make_parallel(K, L):
    """
    Returns edge_list, path list, incidence matrix M, etc.
    Nodes: S, T, and intermediate N(k, d) for k in 0..K-1, d in 1..L-1.
    Edges along path k: S -> N(k,1) -> N(k,2) -> ... -> N(k,L-1) -> T
    """
    S = "S"
    T = "T"
    edges = []
    paths = []
    for k in range(K):
        path_nodes = [S] + [f"N({k},{d})" for d in range(1, L)] + [T]
        path_edges = [(path_nodes[i], path_nodes[i + 1]) for i in range(L)]
        edges.extend(path_edges)
        paths.append(path_edges)

    E = len(edges)   # K * L
    P = len(paths)   # K
    M = np.zeros((P, E))
    edge_idx = {e: i for i, e in enumerate(edges)}
    for j, p in enumerate(paths):
        for e in p:
            M[j, edge_idx[e]] = 1.0
    COUNT_E = M.sum(axis=0)   # each edge belongs to exactly 1 path
    return dict(edges=edges, paths=paths, P=P, E=E, K=K, L=L,
                M=M, COUNT_E=COUNT_E)


# ---------------------------------------------------------------------------
# EXP3-style semi-bandit  (same structure as script.py)
# ---------------------------------------------------------------------------

def run_bandit(K=20, L=6, T=5000, delta=0.25, seed=0,
               eta=None, gamma=None, beta=None,
               mode="path", loss_type="stochastic", loss_stream=None):
    """EXP3-style bandit on parallel paths.

    mode="path"  — path-level EXP3 (K-armed bandit on path losses).
                    This is the natural algorithm when paths are disjoint.
    mode="edge"  — edge-level semi-bandit (György et al. style).
                    Same as script.py. Works well when edges are shared
                    across paths, but has high variance on disjoint paths.
    loss_type    — "stochastic" or "adversarial" (Uniform[0,1] per edge).

    Returns: regret array shape (T,).
    """
    prob = make_parallel(K, L)
    P, E = prob['P'], prob['E']
    M = prob['M']
    COUNT_E = prob['COUNT_E']

    rng = np.random.default_rng(seed)

    # Path 0 is optimal.
    opt_idx = 0
    opt_mask = M[opt_idx]

    if mode == "path":
        # ── Path-level EXP3 (standard K-armed bandit) ─────────────
        # Path losses are in [0, L]. Normalise to [0, 1] for EXP3.
        if eta is None:
            eta = math.sqrt(2 * math.log(max(K, 2)) / (K * T))
        if gamma is None:
            gamma = min(1.0, math.sqrt(K * math.log(max(K, 2)) / T))

        log_w = np.zeros(P)
        cum_alg = 0.0
        cum_path_losses = np.zeros(P)
        regret = np.zeros(T)

        for tt in range(1, T + 1):
            lw = log_w - log_w.max()
            w_bar = np.exp(lw); W_bar = w_bar.sum()
            p = (1 - gamma) * (w_bar / W_bar) + gamma / P
            p /= p.sum()
            ic = rng.choice(P, p=p)

            # Draw all edge losses
            if loss_stream is not None:
                losses = loss_stream[tt - 1]
            elif loss_type == "stochastic":
                mu = np.where(opt_mask, 0.0, delta)
                losses = (rng.random(E) < mu).astype(float)
            else:
                losses = rng.random(E)

            # Path losses (semi-bandit: observe edges on chosen path)
            path_loss_chosen = M[ic] @ losses    # sum of L edge losses

            # IW loss estimator per path (only the chosen path gets estimate)
            # l_hat_k = l_k / p_k if k chosen, else 0
            loss_hat = np.zeros(P)
            loss_hat[ic] = (path_loss_chosen / L) / max(p[ic], 1e-12)  # normalise to [0,1]

            # Update log-weights (EXP3: minimise loss → subtract)
            log_w -= eta * loss_hat

            cum_alg += path_loss_chosen
            # Track all path losses for best-in-hindsight comparator
            all_path_losses = M @ losses     # shape (P,)
            cum_path_losses += all_path_losses
            regret[tt - 1] = cum_alg - cum_path_losses.min()

        return regret

    else:
        # ── Edge-level semi-bandit (György et al. style) ──────────
        if eta is None:
            eta = 0.007
        if gamma is None:
            gamma = 0.077
        if beta is None:
            beta = 0.007

        log_w = np.zeros(P)
        cum_alg = 0.0
        cum_path_losses = np.zeros(P)
        regret = np.zeros(T)

        for tt in range(1, T + 1):
            lw = log_w - log_w.max()
            w_bar = np.exp(lw); W_bar = w_bar.sum()
            p = (1 - gamma) * (w_bar / W_bar) + gamma / P
            p /= p.sum()
            ic = rng.choice(P, p=p)
            cm = M[ic]
            q = (1 - gamma) * ((M.T @ w_bar) / W_bar) + gamma * (COUNT_E / P)

            if loss_stream is not None:
                losses = loss_stream[tt - 1]
            elif loss_type == "stochastic":
                mu = np.where(opt_mask, 0.0, delta)
                losses = (rng.random(E) < mu).astype(float)
            else:
                losses = rng.random(E)

            gprime = np.where(cm,
                              (1.0 - losses + beta) / np.maximum(q, 1e-12),
                              beta / np.maximum(q, 1e-12))
            log_w += eta * (M @ gprime)

            cum_alg += cm @ losses
            cum_path_losses += M @ losses
            regret[tt - 1] = cum_alg - cum_path_losses.min()

        return regret


def run_with_history(K=20, L=6, T=5000, delta=0.25, seed=0,
                     eta=None, gamma=None, loss_stream=None, checkpoints=None):
    """Path-level EXP3 returning (regret, p_history, edge_visits, chosen_paths, snapshots).

    snapshots: {t: q_e (shape E)} at each checkpoint round. q_e is the
    edge-marginal probability induced by p_t at round t.
    """
    prob = make_parallel(K, L)
    P, E = prob['P'], prob['E']
    M = prob['M']
    rng = np.random.default_rng(seed)
    opt_mask = M[0]

    if eta is None:
        eta = math.sqrt(2 * math.log(max(K, 2)) / (K * T))
    if gamma is None:
        gamma = min(1.0, math.sqrt(K * math.log(max(K, 2)) / T))

    log_w = np.zeros(P)
    cum_alg = 0.0
    cum_path_losses = np.zeros(P)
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

        if loss_stream is not None:
            losses = loss_stream[tt - 1]
        else:
            losses = rng.random(E)

        path_loss_chosen = M[ic] @ losses
        loss_hat = np.zeros(P)
        loss_hat[ic] = (path_loss_chosen / L) / max(p[ic], 1e-12)
        log_w -= eta * loss_hat

        cum_alg += path_loss_chosen
        all_path_losses = M @ losses
        cum_path_losses += all_path_losses
        regret[tt - 1] = cum_alg - cum_path_losses.min()

        p_history[tt - 1] = p
        chosen_paths[tt - 1] = ic
        edge_visits += M[ic].astype(np.int64)

        if tt in cp_set:
            # Edge-marginal under path-level EXP3: q_e = sum_k p_k * M[k,e].
            q_e = M.T @ p
            snapshots[tt] = q_e.copy()

    return regret, p_history, edge_visits, chosen_paths, snapshots


def run_with_snapshots(K=20, L=6, T=5000, delta=0.25, seed=0,
                        eta=None, gamma=None, loss_type="stochastic",
                        checkpoints=None):
    """Snapshots of edge-level marginals and the argmax path for the
    edge-level EXP3 variant (so we can visualise q_e on the K*L edges)."""
    if checkpoints is None:
        checkpoints = [max(1, T // 4), max(1, T // 2), max(1, 3 * T // 4), T]
    checkpoints = sorted(set(int(c) for c in checkpoints))
    cp_set = set(checkpoints)

    prob = make_parallel(K, L)
    P, E = prob['P'], prob['E']
    M = prob['M']; COUNT_E = prob['COUNT_E']
    edges = prob['edges']; paths = prob['paths']

    # Use edge-level semi-bandit defaults (so q_e exists per edge)
    if eta is None:   eta = 0.007
    if gamma is None: gamma = 0.077
    beta = 0.007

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

        if loss_type == "stochastic":
            mu = np.where(opt_mask, 0.0, delta)
            losses = (rng.random(E) < mu).astype(float)
        else:
            losses = rng.random(E)

        gprime = np.where(cm,
                          (1.0 - losses + beta) / np.maximum(q, 1e-12),
                          beta / np.maximum(q, 1e-12))
        log_w += eta * (M @ gprime)

        if tt in cp_set:
            learned = paths[int(np.argmax(p))]
            snapshots[tt] = dict(edge_list=list(edges),
                                  edge_vals=q.copy(),
                                  learned_edges=list(learned),
                                  true_opt_edges=list(paths[opt_idx]),
                                  K=K, L=L)

    return snapshots, checkpoints


