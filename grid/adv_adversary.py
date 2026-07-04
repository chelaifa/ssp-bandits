"""
adv_adversary.py — leader-punishing EMA adversary for the 4×4 grid.

The adversary tracks a per-edge exponentially-decayed visit fraction
`ema_e` and subtracts `alpha * ema_e` from each base reward before the
algorithm sees it. Edges the agent has been favoring recently get
penalised; edges it has been neglecting stay clean.

Update rule after the agent commits to `path_t`:
    ema_e <- (1 - eta_adv) * ema_e + eta_adv * 1[e in path_t]

Round-t reward emitted to the algorithm:
    reward_e = clip(base_e - alpha * ema_e, 0, 1)

The base_stream is a fixed T x N_SA matrix produced up-front (e.g. the
variance-matched Bernoulli stream from compare_gap_sweep.py at gap=0).
The reactive component lives entirely in `ema`.

Usage:
    adv = AdaptiveAdversary(base_stream, alpha=0.25, eta_adv=0.01)
    # pass to runners as `reward_stream=adv` — runners will detect the
    # callable and use adv(t) to fetch row t and adv.observe_path(idx)
    # after the round to update the EMA.
"""
import numpy as np


class AdaptiveAdversary:
    def __init__(self, base_stream, alpha, eta_adv=0.01):
        self.base = np.asarray(base_stream, dtype=float)
        self.alpha = float(alpha)
        self.eta = float(eta_adv)
        self.ema = np.zeros(self.base.shape[1], dtype=float)

    def __call__(self, t):
        return np.clip(self.base[t] - self.alpha * self.ema, 0.0, 1.0)

    def observe_path(self, path_indices):
        idx = np.asarray(path_indices, dtype=np.int64)
        self.ema *= (1.0 - self.eta)
        self.ema[idx] += self.eta
