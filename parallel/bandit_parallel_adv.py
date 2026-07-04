"""
bandit_parallel_adv.py — vendored copy of [bandit_parallel.py](bandit_parallel.py)
with adaptive-adversary support. Original stays byte-identical.

Diff vs the original `run_bandit()`:
  - New parameter `reward_stream`: callable returning round-t reward row in
    [0,1] and exposing `observe_path(idx)` for adversary EMA updates. Loss
    is computed internally as `1 - row`.
  - Only `mode="path"` is supported under the adversary (matches
    compare_parallel.py's choice for the canonical comparison setup).
"""
import math
import numpy as np

from bandit_parallel import make_parallel


def run_bandit(K=20, L=6, T=5000, delta=0.25, seed=0,
               eta=None, gamma=None, beta=None,
               loss_stream=None, reward_stream=None):
    prob = make_parallel(K, L)
    P, E = prob['P'], prob['E']
    M = prob['M']

    rng = np.random.default_rng(seed)

    opt_idx = 0
    opt_mask = M[opt_idx]

    if eta is None:
        eta = math.sqrt(2 * math.log(max(K, 2)) / (K * T))
    if gamma is None:
        gamma = min(1.0, math.sqrt(K * math.log(max(K, 2)) / T))

    log_w = np.zeros(P)
    cum_alg = 0.0
    cum_path_losses = np.zeros(P)
    regret = np.zeros(T)

    stream_callable = callable(reward_stream)

    for tt in range(1, T + 1):
        lw = log_w - log_w.max()
        w_bar = np.exp(lw); W_bar = w_bar.sum()
        p = (1 - gamma) * (w_bar / W_bar) + gamma / P
        p /= p.sum()
        ic = rng.choice(P, p=p)

        if stream_callable:
            row = reward_stream(tt - 1)
            losses = 1.0 - row
        elif loss_stream is not None:
            losses = loss_stream[tt - 1]
        else:
            mu = np.where(opt_mask, 0.0, delta)
            losses = (rng.random(E) < mu).astype(float)

        path_loss_chosen = M[ic] @ losses

        loss_hat = np.zeros(P)
        loss_hat[ic] = (path_loss_chosen / L) / max(p[ic], 1e-12)
        log_w -= eta * loss_hat

        if stream_callable:
            reward_stream.observe_path(np.where(M[ic] > 0)[0])

        cum_alg += path_loss_chosen
        all_path_losses = M @ losses
        cum_path_losses += all_path_losses
        regret[tt - 1] = cum_alg - cum_path_losses.min()

    return regret
