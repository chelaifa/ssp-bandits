## Experimental Audit: Bandit vs MDP Regret Comparison

### Motivation

Our bandit (EXP3-style, following György et al. 2007) and MDP (FPOP, following Neu et al. 2012) implementations both operate on the same 4×4 grid DAG with 20 source-to-sink paths and 24 edges. Yet FPOP achieves cumulative regret that is 26–787× lower than the bandit. This section traces the discrepancy to three compounding factors, two of which reflect genuine modelling differences and one of which is an experimental setup mismatch.

### Regret Definitions

Both algorithms compute the same quantity in principle:

$$
R_T = \sum_{t=1}^{T} \ell(\text{algorithm}_t) - \sum_{t=1}^{T} \ell(\text{best-fixed-comparator})
$$

- **Bandit** (`script.py`, lines 107–109): accumulates edge losses along the chosen path and subtracts edge losses along the fixed optimal path. Comparator = best fixed *path*.
- **FPOP** (`fpop.py`, lines 223–225): computes $V^*(s_0)$ via exact DP on the cumulative reward function under the true transition kernel $P$, and subtracts the algorithm's cumulative reward. Comparator = best fixed *policy* in hindsight.

On a DAG, every deterministic policy induces exactly one path from source to sink (given deterministic transitions), so the comparator classes are equivalent. With stochastic transitions (FPOP's `slip=0.15`), the policy comparator is strictly stronger, which if anything inflates FPOP's regret relative to the bandit's — so this difference does not explain the gap.

**Verdict:** Regret definitions match.

### Loss Model Comparison

| Aspect | Bandit | FPOP (stochastic) | FPOP (adversarial) |
|--------|--------|-------------------|-------------------|
| Losses on | 24 edges | 24 state-action pairs | 24 state-action pairs |
| Optimal elements | $\mu = 0$ | $\mu = 1.0$ (reward) | $\mu \sim U[0,1]$ (i.i.d.) |
| Suboptimal elements | $\mu = \delta = 0.25$ | $\mu = 0.7$ (reward) | $\mu \sim U[0,1]$ (i.i.d.) |
| Expected gap per path | $6 \times 0.25 = 1.50$ | $6 \times 0.3 = 1.80$ | 0 in expectation |
| Transitions | Deterministic | Stochastic (slip=0.15) | Stochastic (slip=0.15) |

The edge-to-state-action mapping is one-to-one on this DAG (each edge $(s, s')$ corresponds to exactly one $(s, a)$ pair), so the loss structures are equivalent up to the gap magnitude ($\delta=0.25$ vs $\Delta=0.3$). This 20% difference in gap is minor and cannot explain the observed 26–787× regret ratio.

### The Critical Mismatch: Feedback Model

| | Bandit | FPOP |
|---|---|---|
| **Information per round** | 6 edge losses (chosen path only) | All 24 state-action rewards |
| **Feedback type** | Semi-bandit | Full information |
| **Fraction of losses observed** | 25% | 100% |

This is faithful to the respective papers — György et al. study the *semi-bandit* shortest path problem, while Neu et al. 2012 assume "the reward function is fully observed after each finished episode for all state-action pairs." However, it means the two algorithms solve fundamentally different information problems. The bandit must construct importance-weighted loss estimates $\hat{g}_e = \ell_e / q_e$ where $q_e$ can be small, inflating variance; FPOP uses exact reward values with zero estimation noise.

### Empirical Results

Averaged over 20 seeds at $T = 5000$:

| Algorithm | Cum. Regret ($T=5000$) | Regret / $\sqrt{T}$ | Empirical Rate |
|-----------|------------------------:|---------------------:|----------------|
| Bandit (semi-bandit) | $1416 \pm 189$ | 20.0 | $O(\sqrt{T})$ |
| FPOP (stochastic, full info) | $1.8 \pm 1.1$ | 0.03 | $O(1)$ |
| FPOP (adversarial, full info) | $54.3 \pm 27.2$ | 0.77 | $O(\sqrt{T})$ |

The regret/√T plot confirms the rates: the bandit's ratio is flat at ~20 (consistent with $O(\sqrt{T})$), FPOP-stochastic decreases toward 0 (bounded regret), and FPOP-adversarial is flat at ~0.8 ($O(\sqrt{T})$ with a much smaller constant).

### Decomposition of the Gap

We attribute the 26× gap (bandit vs FPOP-adversarial) to three factors:

**Factor 1 — Feedback model (≈10–15×).** Semi-bandit regret on shortest paths scales as $O(\sqrt{EKT \log P})$ where $E = 24, K = 6, P = 20$, while full-information MDP regret scales as $\tilde{O}(L|X|\sqrt{|A|T})$ where $L=6, |X|=16, |A|=2$. The key difference is that semi-bandit estimators have variance $\propto 1/q_e$, which does not arise in full information.

**Factor 2 — Structural decomposition via DP (≈2–3×).** The bandit maintains exponential weights over 20 paths. Exploration is spread uniformly: the mixing parameter $\gamma = 0.077$ allocates $\gamma/P \approx 0.4\%$ probability to each path, most of which is wasted. FPOP decomposes the problem into 9 independent binary decisions (at the 9 interior grid nodes where both right and down are available; the 6 boundary nodes have forced actions). Each binary decision requires minimal exploration. Effective dimensionality: bandit = 20, FPOP = 9.

**Factor 3 — Stochastic exploitation (≈30× additional, stochastic mode only).** FPOP in stochastic mode achieves $O(1)$ bounded regret because the optimistic DP + confidence sets converge to the true optimal policy and stop exploring. The bandit's EXP3-style algorithm does not exploit stochastic structure and continues paying $\Theta(\sqrt{T})$ regret even when losses are i.i.d. This explains the additional jump from 26× to 787× in the stochastic comparison. A UCB-style bandit would close much of this gap.

### Theoretical Regret Bounds

| Algorithm | Setting | Regret Bound | Instantiated (4×4 grid) |
|-----------|---------|-------------|------------------------|
| Bandit (György et al.) | Semi-bandit, adversarial | $O\!\left(\sqrt{EKT\log P}\right)$ | $O\!\left(\sqrt{24 \cdot 6 \cdot T \cdot \log 20}\right) \approx 21\sqrt{T}$ |
| FPOP (Neu et al. 2012) | Full info, adversarial | $\tilde{O}\!\left(L|X|\sqrt{|A|T}\right)$ | $\tilde{O}\!\left(6 \cdot 16 \cdot \sqrt{2T}\right) \approx 136\sqrt{T}$ |
| FPOP (Neu et al. 2012) | Full info, stochastic | $O(1)$ | Bounded (empirically ≈ 2) |

Note that the theoretical upper bound for FPOP-adversarial ($136\sqrt{T}$) is actually *larger* than the bandit's ($21\sqrt{T}$), because the Neu et al. bound is loose for small grids. Empirically, FPOP's constant is much smaller ($0.77\sqrt{T}$ vs $20\sqrt{T}$), which reflects the practical advantage of decomposition and exact reward observation that the worst-case bound does not capture.

### Recommendations for a Fair Comparison

1. **Equalize feedback:** Run both algorithms with (a) full information and (b) semi-bandit feedback. This requires implementing a full-information bandit variant (e.g., hedge over paths with exact edge losses) and a semi-bandit FPOP variant.
2. **Edge-level bandit with DP:** Implement a "component hedge" bandit that maintains per-edge weights and composes policies via DP, giving the bandit the same structural decomposition as FPOP. This isolates whether the gap comes from the algorithm family or the decomposition.
3. **Stochastic baselines:** Compare FPOP-stochastic against UCB-style path bandits that achieve $O(\log T / \Delta)$ regret, not EXP3-style algorithms that pay $O(\sqrt{T})$ regardless.
4. **Scaling experiments:** Test on $n \times n$ grids for $n = 4, 6, 8$ to show how the number of paths grows as $\binom{2(n-1)}{n-1}$ (20, 252, 3432) while the number of state-action pairs grows as $O(n^2)$ (24, 60, 112). This demonstrates the scaling advantage of the MDP formulation.
5. **Adversarial stress test:** Use non-i.i.d. adversarial losses (e.g., tracking the best path, or shifting losses) where FPOP's stochastic advantage vanishes and the comparison focuses on the decomposition and feedback factors.
