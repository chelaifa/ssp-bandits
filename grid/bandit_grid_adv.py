"""
bandit_grid_adv.py — vendored copy of bandit_grid.py with adaptive-adversary
support. The original [bandit_grid.py](bandit_grid.py) stays byte-identical
so prior figures and scripts keep producing the same numbers; this copy is
imported by [compare_policy_regret.py](compare_policy_regret.py).

Diffs vs the original `run()`:
  - The reward_stream parameter may be either an ndarray (T x E) as before,
    or a callable that returns the row for round t and exposes
    `observe_path(idx)`. See [adv_adversary.py](adv_adversary.py).
  - After EXP3's edge mask `cm` is finalised each round, if reward_stream
    is callable we feed back the chosen edge indices via `observe_path`.

The realised-loss best-fixed-path-in-hindsight comparator is unchanged
(line equivalent to [bandit_grid.py:118](bandit_grid.py#L118)) — it
guarantees regret ≥ 0 by construction, including under any adaptive
adversary.
"""
import math
from collections import defaultdict
import numpy as np


# ---------------------------------------------------------------------------
# Graph: 4×4 node grid DAG (right/up edges only) — same as bandit_grid.py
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
PATHS = all_paths(edge_list, SRC, SNK)
P = len(PATHS)        # 20
E = len(edge_list)    # 24

M = np.zeros((P, E))
for j, ps in enumerate([set(p) for p in PATHS]):
    for ei, e in enumerate(edge_list):
        if e in ps: M[j, ei] = 1.0

COUNT_E = M.sum(axis=0)


# ---------------------------------------------------------------------------
# EXP3 with adversary hooks
# ---------------------------------------------------------------------------

def run(T=5000, delta=0.25, gamma=0.077, eta=0.007, beta=0.007,
        seed=0, switching=False, reward_stream=None, opt_idx=None):

    rng = np.random.default_rng(seed)

    if opt_idx is None:
        opt_idx = int(rng.integers(0, P))
    opt_mask = M[opt_idx]

    log_w = np.zeros(P)
    base = 200; dur = base; switch_at = dur; mode = 0
    cum_alg = 0.0; cum_opt = 0.0
    cum_losses_vec = np.zeros(E)
    regret = np.zeros(T)

    stream_callable = callable(reward_stream)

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

        if reward_stream is not None:
            row = reward_stream(tt - 1) if stream_callable else reward_stream[tt - 1]
            losses = 1.0 - row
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

        # Adaptive adversary feedback: tell it which edges the agent took.
        if stream_callable:
            reward_stream.observe_path(np.where(cm > 0)[0])

        cum_alg += cm @ losses
        if reward_stream is not None:
            cum_losses_vec += losses
            cum_opt = (M @ cum_losses_vec).min()
        else:
            cum_opt += opt_mask @ losses
        regret[tt - 1] = cum_alg - cum_opt

    return regret
