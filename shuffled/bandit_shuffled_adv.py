"""
bandit_shuffled_adv.py — vendored copy of [bandit_shuffled.py](bandit_shuffled.py)
with adaptive-adversary (per-edge EMA) support.

Diff vs the original `run_bandit()`:
  - `reward_stream`: callable returning the round-t reward row in [0,1]
    (length E = number of edges) and exposing `observe_path(idx)` for the
    adversary to update its per-edge EMA. Losses are computed as
    `1 − reward[e]` internally; the rest of the runner is unchanged.

Same per-edge Bernoulli loss model as the original; comparator stays
best-fixed-path-in-hindsight when `reward_stream` is supplied.
"""
import numpy as np

from bandit_shuffled import make_shuffled, default_hypers


def run_bandit(K=2, L=8, T=5000, delta=0.25, seed=0,
               hypers=None, losses_stream=None, reward_stream=None):
    prob = make_shuffled(K, L)
    P, E = prob['P'], prob['E']
    M = prob['M']; COUNT_E = prob['COUNT_E']

    if hypers is None: hypers = default_hypers(K, L, T)
    eta, gamma, beta = hypers['eta'], hypers['gamma'], hypers['beta']

    rng = np.random.default_rng(seed)

    opt_idx = 0
    opt_mask = M[opt_idx]
    use_hindsight = (losses_stream is not None) or (reward_stream is not None)
    cum_losses_vec = np.zeros(E) if use_hindsight else None
    stream_callable = callable(reward_stream)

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

        if stream_callable:
            row = reward_stream(tt - 1)
            losses = 1.0 - np.asarray(row)
        elif losses_stream is not None:
            losses = losses_stream[tt - 1]
        else:
            mu = np.where(opt_mask, 0.0, delta)
            losses = (rng.random(E) < mu).astype(float)

        gprime = np.where(cm,
                          (1.0 - losses + beta) / np.maximum(q, 1e-12),
                          beta / np.maximum(q, 1e-12))

        log_w += eta * (M @ gprime)

        if stream_callable:
            idx = np.flatnonzero(cm).astype(np.int64)
            reward_stream.observe_path(idx)

        cum_alg += cm @ losses
        if use_hindsight:
            cum_losses_vec += losses
            cum_opt = (M @ cum_losses_vec).min()
        else:
            cum_opt += opt_mask @ losses
        regret[tt - 1] = cum_alg - cum_opt

    return regret, opt_idx
