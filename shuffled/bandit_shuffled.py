"""
Bandit (EXP3-style, semi-bandit feedback) on the SHUFFLED-PATHS DAG.

Graph structure (K = layer width, L = path length):
    Layer 0: source S
    Layers 1..L-1: K nodes each (all-to-all between adjacent layers)
    Layer L: sink T

Total paths : K^(L-1)
Total edges : 2K + (L-2) * K^2
Path length : L

LOSS MODEL — per-edge Bernoulli (aligned with grid / parallel / bottleneck):
    Path 0 is designated optimal; all L edges on it have mean 0.
    All other edges have mean delta (default 0.25).
    Losses are Bernoulli, drawn independently per edge per round.

EXP3 here is the edge-mode (semi-bandit) estimator of György et al.:
    g'_e = (1 - loss_e + β) / q_e   if e on chosen path,   else β / q_e
where q_e = (1−γ)·(M^T w / W) + γ·COUNT_E/P is the marginal edge sampling
probability under the current mixture.

`losses_stream` (shape (T, E)) overrides the internal Bernoulli draw and
switches the comparator to best-fixed-path-in-hindsight on the realised
stream — matches grid/bottleneck conventions.
"""
import math
import numpy as np
from itertools import product as iproduct


# ---------------------------------------------------------------------------
# Graph builder
# ---------------------------------------------------------------------------

def make_shuffled(K, L):
    """Build the layered fully-connected DAG. Returns dict with M, edges, etc."""
    S, T = "S", "T"
    layers = {0: [S]}
    for d in range(1, L):
        layers[d] = [(d, i) for i in range(K)]
    layers[L] = [T]

    edges = []
    edge_idx = {}
    for d in range(L):
        for u in layers[d]:
            for v in layers[d + 1]:
                edge_idx[(u, v)] = len(edges)
                edges.append((u, v))

    n_free = L - 1
    P = K ** n_free
    E = len(edges)

    M = np.zeros((P, E))
    for p_idx, choices in enumerate(iproduct(range(K), repeat=n_free)):
        cur = S
        for d in range(L):
            nxt = layers[d + 1][choices[d]] if d < n_free else T
            M[p_idx, edge_idx[(cur, nxt)]] = 1.0
            cur = nxt

    COUNT_E = M.sum(axis=0)
    return dict(S=S, T=T, layers=layers, edges=edges, edge_idx=edge_idx,
                M=M, P=P, E=E, K=K, L=L, COUNT_E=COUNT_E, n_free=n_free)


def default_hypers(K, L, T):
    """Sensible edge-mode EXP3 hyperparameters for the shuffled DAG."""
    return dict(eta=0.015, gamma=0.10, beta=0.007)


# ---------------------------------------------------------------------------
# Edge-mode EXP3
# ---------------------------------------------------------------------------

def run_bandit(K=2, L=8, T=5000, delta=0.25, seed=0,
               hypers=None, losses_stream=None):
    """Edge-mode EXP3 on the shuffled DAG with per-edge Bernoulli losses.

    Returns: (regret, opt_idx). When `losses_stream` is given, the
    comparator is best fixed path in hindsight on the realised stream;
    otherwise it is the (known) optimal path 0.
    """
    prob = make_shuffled(K, L)
    P, E = prob['P'], prob['E']
    M = prob['M']; COUNT_E = prob['COUNT_E']

    if hypers is None: hypers = default_hypers(K, L, T)
    eta, gamma, beta = hypers['eta'], hypers['gamma'], hypers['beta']

    rng = np.random.default_rng(seed)

    opt_idx = 0
    opt_mask = M[opt_idx]
    use_hindsight = losses_stream is not None
    cum_losses_vec = np.zeros(E) if use_hindsight else None

    log_w = np.zeros(P)
    cum_alg = 0.0; cum_opt = 0.0
    regret = np.zeros(T)

    for tt in range(1, T + 1):
        lw    = log_w - log_w.max()
        w_bar = np.exp(lw); W_bar = w_bar.sum()
        p     = (1 - gamma) * (w_bar / W_bar) + gamma / P
        p    /= p.sum()
        ic    = rng.choice(P, p=p)
        cm    = M[ic]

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

    return regret, opt_idx


if __name__ == "__main__":
    for K, L in [(2, 4), (2, 6), (2, 8), (3, 4)]:
        P = K ** (L - 1)
        r, _ = run_bandit(K=K, L=L, T=5000, seed=0)
        print(f"K={K}, L={L}, P={P}: final regret={r[-1]:.1f}")
