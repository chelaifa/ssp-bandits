# Mechanism figures — interpretation & code walkthrough

*A standalone reading guide for the three v2 mechanism figures produced by*
*`grid/compare_exp3_fpop.py`, `bottleneck/compare_bottleneck.py`, and*
*`parallel/compare_parallel.py`.*

---

## 1. Executive summary

We compare two shortest-path learners on three DAGs under an **identical
adversarial reward stream**:

| Graph | Where it lives | $|V|$/structure | $P$ (paths) | $|E|$ (edges / $(s,a)$) |
|---|---|---|---|---|
| 4×4 grid | [grid/](../grid/) | staircase R/D, 16 nodes | 20 | 24 |
| Bottleneck ($W=4$) | [bottleneck/](../bottleneck/) | two $W$-fans joined at a central node | $W^2 = 16$ | $4W = 16$ |
| Parallel ($K=6,L=6$) | [parallel/](../parallel/) | $K$ disjoint length-$L$ chains | $K = 6$ | $KL = 36$ |

**Experimental conditions — identical across algorithms.**

- Deterministic transitions, `slip = 0`.
- At each round $t$ we draw an $|E|$-vector of Uniform $[0,1]$ numbers.
  EXP3 consumes them as edge *losses* $\ell_e = 1 - r_e$ (semi-bandit:
  only the edges of the chosen path are revealed). FPOP consumes the
  same realised vector as $(s,a)$ *rewards* $r_{s,a}$ (full information:
  every $(s,a)$ reward is observed each round).
- Comparator in both cases is the **best fixed path in hindsight on the
  realised stream** — computed by EXP3 as
  `(M @ cum_losses_vec).min()` ([grid/bandit_grid.py:173](../grid/bandit_grid.py#L173))
  and by FPOP as $V^\star_t(\text{SRC})$ under the *known* $P$
  ([grid/fpop_grid.py:313-314](../grid/fpop_grid.py#L313-L314)). Under
  `slip=0` these are the same quantity.
- Regret rate expected: Õ$(\sqrt T)$ for both. EXP3 bound scales with
  path count $P$; FPOP bound scales with the number of MDP
  decision points $|X|$.

**One-paragraph reading of the three mechanism figures.** Row 1 plots
cumulative path-visit counts against $t$ for a single seed. EXP3's
lines **fan out slowly and stay close together** — its path-sampling
distribution $p_t$ is a Boltzmann soft-max over IW-estimator weights,
so several paths retain non-trivial probability for thousands of
rounds. FPOP's lines instead grow in **bursts separated by
plateaux** — the algorithm hard-commits to one path via $\arg\max$ of
a perturbed-optimistic-DP, then resets the perturbations at each
epoch-doubling trigger and often commits to a different path. Rows
2–3 confirm the same story spatially: EXP3's edge marginals $q_e$ are
diffuse even at $t=T$, FPOP's cumulative $(s,a)$ visit counts are
sharply concentrated on one or two paths. Neither algorithm is
required to "agree" at $T$: the comparator is per-seed best-in-hindsight,
not a shared ground truth.

---

## 2. Experimental setup

### 2.1 The fair shared stream

Entry point in each compare script:

```python
# grid/compare_exp3_fpop.py:69-72
def shared_reward_stream(seed, T):
    rng = np.random.default_rng(seed)
    return rng.random((T, N_SA))
```

The returned array has shape $(T, |E|)$. Column $i$ holds the Uniform $[0,1]$
draw for edge / $(s,a)$ index $i$ at round $t = \text{row}$. The two
algorithms re-interpret the same numbers:

- **EXP3** (loss-minimising): `losses = 1.0 - reward_stream[tt-1]` at
  [grid/bandit_grid.py:159-160](../grid/bandit_grid.py#L159-L160).
- **FPOP** (reward-maximising): `rf = {sa_order[i]: float(row[i]) for i in range(len(sa_order))}`
  at [grid/fpop_grid.py:301-303](../grid/fpop_grid.py#L301-L303).

Since $\text{regret}_\text{loss}(\ell=1-r) = \text{regret}_\text{reward}(r)$
on the same stream, the two bookkeepings are directly comparable.

### 2.2 Canonical edge ↔ $(s,a)$ bijection

The mapping matters because both algorithms must index the *same*
physical edge with the *same* column of the stream.

- **Grid**: each edge $((r,c),(r',c'))$ is paired with $(s=(r,c),\,a\in\{0,1\})$
  where $a=0$ means "right", $a=1$ means "down"
  ([grid/compare_exp3_fpop.py:50-63](../grid/compare_exp3_fpop.py#L50-L63)).
  The bijection is checked with `assert set(edge_sa) == SA_SET`.
- **Bottleneck**: the graph is constructed so that bandit's `edge_list`
  and FPOP's `SA` are enumerated identically — verified by
  `verify_bijection(W)` at [bottleneck/compare_bottleneck.py:65-77](../bottleneck/compare_bottleneck.py#L65-L77).
- **Parallel**: the two native orderings *differ*. The bandit indexes
  edges path-then-depth (`i = k*L + d`); FPOP indexes SA depth-then-path.
  The compare script builds a permutation `fpop_perm` that maps FPOP's
  native SA column back to canonical `k*L + d` order
  ([parallel/compare_parallel.py:58-82](../parallel/compare_parallel.py#L58-L82)).
  On the stream side FPOP consumes
  `fpop_stream_viz = stream_viz[:, FPOP_PERM[K]]` ([parallel/compare_parallel.py:213-214](../parallel/compare_parallel.py#L213-L214));
  on the visit-snapshot side we apply the inverse
  `inv = np.argsort(FPOP_PERM[K])` to re-align FPOP's visit array with
  the bandit's canonical edge list ([parallel/compare_parallel.py:244](../parallel/compare_parallel.py#L244),
  [parallel/compare_parallel.py:286](../parallel/compare_parallel.py#L286)).

### 2.3 Hyperparameters actually used

| Symbol | Meaning | Grid | Bottleneck $W=4$ | Parallel $K=6$ |
|---|---|---|---|---|
| $T$ | rounds | 2000 | 5000 | 5000 |
| seeds | regret figure | 10 | 20 | 20 |
| $\gamma$ | EXP3 mixing | 0.077 | 0.10 | default |
| $\eta_\text{exp3}$ | EXP3 step | 0.007 | 0.015 | default |
| $\beta$ | EXP3 implicit exploration | 0.007 | 0.007 | default |
| $\eta_\text{fpop}$ | FPOP perturbation scale | 0.08 | 0.0001 | default |
| $\delta$ | FPOP confidence | 0.05 | default | default |

Values pulled from [grid/compare_exp3_fpop.py:36-39](../grid/compare_exp3_fpop.py#L36-L39),
[grid/compare_exp3_fpop.py:77-81](../grid/compare_exp3_fpop.py#L77-L81),
[bottleneck/compare_bottleneck.py:40-51](../bottleneck/compare_bottleneck.py#L40-L51).

---

## 3. Algorithm walkthrough

### 3.1 EXP3 (combinatorial semi-bandit)

The grid file [grid/bandit_grid.py](../grid/bandit_grid.py) holds the
canonical implementation; the bottleneck/parallel variants are identical
in structure, only the graph data (edge list, incidence matrix `M`,
`COUNT_E`) differs. Per-round recipe:

**Step 1 — path sampling distribution.**
$$
p_t(k) \;=\; (1-\gamma)\,\frac{\bar w_k}{\bar W} \;+\; \frac{\gamma}{P},
\qquad I_t \sim p_t
$$
([grid/bandit_grid.py:151-155](../grid/bandit_grid.py#L151-L155)). The
mixing weight $\gamma$ forces a minimum exploration rate of $\gamma/P$
on every path; without it the IW estimator below would have unbounded
variance.

**Step 2 — edge marginal.** The same $p_t$ induces a distribution
over edges:
$$
q_t(e) \;=\; (1-\gamma)\,\frac{(M^\top \bar w)_e}{\bar W} \;+\;
\gamma \,\frac{\text{COUNT}_E(e)}{P}
$$
([grid/bandit_grid.py:157](../grid/bandit_grid.py#L157)). $q_t(e)$ is
literally the probability that the next sampled path covers edge $e$.
**Row 2 of every mechanism figure plots exactly this quantity** at four
checkpoints.

**Step 3 — importance-weighted gain with implicit exploration.**
$$
g'_e \;=\;
\begin{cases}
(1 - \ell_e + \beta)/q_t(e) & \text{if } e \in \text{path}_{I_t} \\
\beta / q_t(e) & \text{otherwise}
\end{cases}
$$
([grid/bandit_grid.py:165-167](../grid/bandit_grid.py#L165-L167)). This
is the Györfi–Kocsis–Szepesvári–Neu correction: shifting by $\beta$ in
the numerator on observed edges and adding $\beta/q$ on unobserved
edges gives an *optimistic* estimator with $O(\sqrt{T \log P})$ high
probability regret, curing EXP3's naked $1/q$ blow-ups.

**Step 4 — multiplicative weight update.**
$$
\log w_k \;\mathrel{+}=\; \eta \sum_{e \in \text{path}_k} g'_e
\;=\; \eta\,(M g')_k
$$
([grid/bandit_grid.py:168](../grid/bandit_grid.py#L168)). A path whose
edges look good (low loss, high gain) gains log-weight, reducing its
future loss contribution.

**Step 5 — regret bookkeeping on a shared stream.** We compare against
the *best fixed path in hindsight*:
```python
# grid/bandit_grid.py:170-177
cum_alg += cm @ losses
cum_losses_vec += losses
cum_opt = (M @ cum_losses_vec).min()
regret[tt - 1] = cum_alg - cum_opt
```
`(M @ cum_losses_vec)` is the $P$-vector of cumulative losses per path;
`.min()` is the best one so far.

**Instrumented variant.** `run_with_history` at
[grid/bandit_grid.py:126-186](../grid/bandit_grid.py#L126-L186) is the
same loop but additionally records:
- `p_history[t] = p` — full sampling distribution at each round;
- `chosen_paths[t] = ic` — the sampled path index;
- `edge_visits[e]` — cumulative visit count per edge;
- `snapshots[tc] = q.copy()` at each checkpoint $tc \in \{T/4,T/2,3T/4,T\}$.
The snapshots dictionary is what drives row 2 of the mechanism figures.

### 3.2 FPOP (Follow the Perturbed Optimistic Policy)

Neu–György–Szepesvári, AISTATS 2012. Implementation in
[grid/fpop_grid.py](../grid/fpop_grid.py) (canonical) with matching
variants for bottleneck and parallel. FPOP gets **full-information**
feedback (every $(s,a)$ reward is observed each round) but faces
**unknown transition probabilities** — though under `slip=0` the
transitions are deterministic and the optimistic DP reduces to ordinary
DP on the perturbed rewards.

**Step 1 — confidence sets over transitions.** For each $(s,a)$, let
$N_e(s,a)$, $M_e(s,a,\cdot)$ be the visit- and transition-counts
*frozen at the start of the current epoch*, and let $\hat P_{sa} =
M_e/N_e$. The confidence radius is
$$
\text{rad}_{sa} \;=\; \min\!\Bigl(\sqrt{\tfrac{2\,|X_{l+1}|\,\log(\cdot)}{\max(1,N_e)}},\; 2\Bigr)
$$
([grid/fpop_grid.py:283-289](../grid/fpop_grid.py#L283-L289)).

**Step 2 — perturbed optimistic rewards.**
$$
\tilde r_{sa} \;=\; R_{t-1}(s,a) \;+\; Y_{sa}, \quad Y_{sa} \sim \text{Exp}(\eta)
$$
([grid/fpop_grid.py:291](../grid/fpop_grid.py#L291)). The exponential
perturbation is the Follow-the-Perturbed-Leader trick — even under full
information, hard-committing to $\arg\max_\pi V^{\tilde r}_\pi$ would
freeze on one path; the noise is what makes FPL explore.

**Step 3 — optimistic dynamic programming.** `optimistic_dp(rp, conf)`
at [grid/fpop_grid.py:124-141](../grid/fpop_grid.py#L124-L141) runs
backward induction. At each state, for each action, it picks the
transition model inside the $L_1$-ball around $\hat P_{sa}$ that
*maximises* the resulting $Q$-value via `opt_shift`
([grid/fpop_grid.py:106-121](../grid/fpop_grid.py#L106-L121)), shifting
budget $\text{rad}/2$ toward the best next-state. This is
"optimism under uncertainty" — under-visited $(s,a)$ pairs get large
radii and are therefore ranked optimistically, guaranteeing future
exploration.

**Step 4 — play and observe.** The agent plays $\pi_t$ from SRC to SNK,
samples next-states from the *true* transitions $P_t$
([grid/fpop_grid.py:294-300](../grid/fpop_grid.py#L294-L300)), and
observes full-information rewards $r_t(s,a)$ for every $(s,a)$,
accumulating them into $R_t$
([grid/fpop_grid.py:301-310](../grid/fpop_grid.py#L301-L310)).

**Step 5 — regret vs. the in-hindsight best policy.**
```python
# grid/fpop_grid.py:312-314
cum_alg += sum(rf[(s, a)] for (s, a, _) in path)
V_star, _ = exact_dp(Rc, Pt)
regret[t - 1] = V_star[SRC] - cum_alg
```
`exact_dp(Rc, Pt)` computes the optimal value on the *realised*
cumulative reward and *known* transition model — i.e., the best fixed
policy in hindsight. Under `slip=0` this coincides exactly with EXP3's
`(M @ cum_losses_vec).min()` comparator.

**Epoch doubling (the source of the bursts).** At the end of each round
FPOP checks `any(nc[sa] >= max(1, Ne[sa]))` ([grid/fpop_grid.py:321-325](../grid/fpop_grid.py#L321-L325)).
If any $(s,a)$'s within-epoch visits reach its epoch-start count, the
epoch ends: new counts $(N_e, M_e)$ are frozen and — critically — **all
perturbations $Y_{sa}$ are resampled**. Each resample flips FPOP's
committed path almost certainly (exponential tails), which is what
produces the staircase-with-plateaux pattern visible in row 1 of the
mechanism figures.

**Instrumented variant.** `run_with_history` at
[grid/fpop_grid.py:250-331](../grid/fpop_grid.py#L250-L331) additionally
records:
- `path_history[t]` — the length-$L$ tuple of edges traversed at round $t$;
- `sa_visits[i]` — cumulative $(s,a)$ visit counts at $T$ in `sa_order`;
- `snapshots[tc] = np.array([Nt[sa] for sa in order])` — the same at
  each checkpoint, in the order specified by the caller (matches
  canonical edge order for grid/bottleneck, FPOP-native for parallel,
  to be inverse-permuted by the compare script).

### 3.3 Direct EXP3 ↔ FPOP contrast

| | EXP3 | FPOP |
|---|---|---|
| Feedback | semi-bandit (only edges on played path) | full information (every $(s,a)$) |
| Action choice | stochastic, $I_t \sim p_t$ (soft) | deterministic $\arg\max$ of perturbed DP (hard) |
| Exploration mechanism | mixing weight $\gamma$ + implicit $\beta$ | $Y_{sa}\sim\text{Exp}(\eta)$, resampled per epoch |
| Memory unit | path weights $w\in\mathbb R^P$ | $(s,a)$ cumulative rewards $R\in\mathbb R^{|SA|}$ |
| Regret bound scaling | $\sqrt{L^2 T \log P}$ | $L|X|\sqrt{|A| T \log(\cdot)}$ |
| Regret rate under fair stream | Õ$(\sqrt T)$ | Õ$(\sqrt T)$ |

Row 1 of the figures makes the "soft vs hard" distinction visible; rows
2–3 make the "marginal vs visit-count" distinction visible.

---

## 4. Reading the three mechanism figures

Each figure has the same **3×4 grid** layout built with
`matplotlib.gridspec.GridSpec(3, 4, height_ratios=[1.2, 1.0, 1.0])`
([grid/compare_exp3_fpop.py:184-185](../grid/compare_exp3_fpop.py#L184-L185)):

- **Row 1** spans four columns as two wide panels: left = EXP3
  cumulative path-visit count, right = FPOP cumulative path-visit count.
- **Row 2**: four EXP3 snapshots of edge marginal $q_e$ at $t \in
  \{T/4, T/2, 3T/4, T\}$.
- **Row 3**: four FPOP snapshots of cumulative $(s,a)$ visit counts,
  per-panel normalised by the max, at the same four $t$'s.

In every row-1 panel the **top-4 paths by final visit count** are
coloured from `tab10`, every other path is a thin grey line, and the
**best-fixed-path-in-hindsight** is over-plotted in **bold black
($\text{lw}=2.4$, $\text{zorder}=5$)**
([grid/compare_exp3_fpop.py:193-207](../grid/compare_exp3_fpop.py#L193-L207)).

### 4.1 Grid 4×4

*Figure:* [grid/figures/grid_mechanism.png](../grid/figures/grid_mechanism.png)
  ($T = 2000$, seed 0, $P = 20$, $|E| = 24$).

**Row 1 — cumulative path-visit count.** The $y$-axis is the integer
count "number of rounds in $[1,t]$ that path $k$ was chosen". The
instantaneous slope of a line equals the sampling probability of that
path at that time. Because the total slope across all $k$ sums to 1, a
perfectly uniform sampler would trace 20 parallel lines with slope
$1/20$.

- **EXP3 (left):** the top-4 lines reach final counts in the
  $\sim 100$–$500$ range, and their slopes remain visibly similar
  throughout $[1,T]$ — the mixing weight $\gamma = 0.077$ alone floors
  every path's probability at $\gamma/P \approx 0.004$, and the soft-max
  over IW weights never compresses that distribution very sharply on
  only $T=2000$ rounds. The black best-in-hindsight line is usually
  among the top-$4$ but need not be #1; if it isn't, the algorithm
  simply hasn't had enough rounds to resolve the small gap. That's
  fine: total regret on the best-not-top-1 path is $O(\sqrt T)$ by
  design.
- **FPOP (right):** each line is piecewise-linear with visible
  slope-changes at the epoch boundaries. Inside an epoch FPOP hard-commits
  to one path (slope = 1) and the other 19 lines are flat; at each epoch
  the $Y_{sa}$ perturbations are resampled
  ([grid/fpop_grid.py:325](../grid/fpop_grid.py#L325)), the
  optimistic DP picks a (likely different) $\pi_t$, and a different
  line starts climbing. The horizontal plateaux are the signature of
  full-information + hard-argmax + epoch doubling.

**Row 2 — EXP3 edge marginals $q_e$.** `draw_grid` colours each edge by
$q_e \in [0,1]$ and adds a blue halo on the comparator path, a gold halo
on the learned path. At $t = T/4$ the map is nearly uniform
($q_e \approx 1/\!\!\!$(average paths per edge)): the algorithm is still
warming up. By $t = T$ most mass has concentrated onto one staircase
from SRC = $(0,0)$ to SNK = $(3,3)$, but many edges retain $q_e \sim 0.1$
— EXP3 never stops hedging. Note that under the fair adversarial
stream **no staircase is privileged a priori**: the particular one
that lights up depends on which sequence of 6 Uniform $[0,1]$ draws
summed lowest for this seed.

**Row 3 — FPOP cumulative visit counts.** The colour is
`visits_at / max(visits_at)` at each checkpoint so the colour scale
adapts to the growing dynamic range. The picture is far more
concentrated than EXP3's: a "spine" of 6 edges traces FPOP's current
favourite path, with thin side-branches marking previous-epoch
commitments. Observe that edges adjacent to SRC = $(0,0)$ have higher
raw counts than edges adjacent to SNK because every episode starts at
SRC and the 2 SRC-incident edges share *all* traffic; by contrast, each
individual SNK-incident edge only collects traffic from paths that
arrive via its own predecessor.

**Joint takeaway (grid).** On a graph with 20 paths of equal length,
EXP3's soft distribution and FPOP's hard-commit strategy both achieve
regret within noise of one another (see the regret figure
[grid/figures/exp3_fpop_fair.png](../grid/figures/exp3_fpop_fair.png)),
but they do so via completely different internal dynamics — one by
slowly concentrating a distribution, the other by cycling through a
sequence of single-path commitments.

### 4.2 Bottleneck $W=4$

*Figure:* [bottleneck/figures/bottleneck_mechanism_W4.png](../bottleneck/figures/bottleneck_mechanism_W4.png)
 ($T=5000$, seed 0, $P = W^2 = 16$, $|E| = 4W = 16$).

**Graph structure to keep in mind.** The bottleneck DAG has two
$W$-fans: $S \to A_0,\dots,A_{W-1} \to B \to C_0,\dots,C_{W-1} \to T$.
Every path traverses the two *bottleneck edges* $A_i \to B$ and $B \to
C_j$; what distinguishes paths is the choice $(i, j) \in [W]\times[W]$.
On every row-2 / row-3 panel the two centre-of-graph edges are almost
always saturated (colour at the top of the scale) — this is structural,
not learned, and the reader should **ignore the bottleneck edges when
comparing panels**. The interesting dynamic is on the $2W$ fan edges.

**Row 1.** Same staircase-of-cumulative-visits plot as the grid. EXP3
again spreads across a handful of $(i,j)$ combos; FPOP commits to a
single $(i,j)$ per epoch. The number of epochs that fire in $T=5000$
rounds is small because the doubling trigger grows geometrically —
typically 5–8 visible slope-changes on FPOP's top-1 line.

**Row 2 (EXP3 $q_e$).** By $T$ only two or three fan edges on each side
retain appreciable $q_e$; the rest go cold. The blue-halo comparator
path singles out the best $(i^\star, j^\star)$ for this seed.

**Row 3 (FPOP visit counts).** FPOP's "picked" fan-edge pair gets most
of the traffic. An interesting asymmetry: the left fan ($S\to A_i$)
counts up faster than the right fan ($B \to C_j$) only if FPOP happened
to commit to the same $i$ across several epochs while varying $j$ —
this is visible whenever the left-fan panel has a single saturated
edge but the right-fan panel has two or three mid-intensity edges.

**Joint takeaway (bottleneck).** Since $P = W^2$ grows quadratically
in $W$ while $|X|$ (MDP decision points) only grows linearly, one
expects FPOP's bound to tighten relative to EXP3 as $W$ increases.
The $W$-sweep table in [bottleneck/compare_bottleneck.py](../bottleneck/compare_bottleneck.py)
confirms this: EXP3/FPOP ratio goes from $1.50\times$ at $W=3$ to
$0.82\times$ at $W=6$.

### 4.3 Parallel $K=6, L=6$

*Figure:* [parallel/figures/parallel_mechanism_K6.png](../parallel/figures/parallel_mechanism_K6.png)
 ($T=5000$, seed 0, $P = K = 6$, $|E| = KL = 36$).

**Graph structure to keep in mind.** $K$ disjoint chains of length $L$
share only source and sink; there is a **single MDP decision point at
SRC** (pick one of $K$ first-edges; the rest of the path is forced).
So the FPOP decomposition over $(s,a)$ collapses to a $K$-armed bandit
*with full-information* feedback, while EXP3 still sees this as a
$P$-armed bandit (in path space the two problems are identical since
$P = K$, but EXP3's IW estimator operates per-edge and incurs extra
variance proportional to $L$).

**Row 1.** Both sides show 6 lines; the shapes of the two sides are
nearly mirror-image because under the fair stream both algorithms face
the same $K$-armed adversarial problem. Small divergences are due to
(a) EXP3's $\gamma$ / $\beta$ mixing vs FPOP's exponential perturbation,
and (b) the IW vs full-info variance gap.

**Row 2 (EXP3 $q_e$).** Each of the 6 parallel strands should light up
homogeneously along its length (since every edge in a strand has the
same $q_e$ — they're all covered together iff the strand is chosen).
By $t=T$ one strand dominates.

**Row 3 (FPOP visit counts).** Same concentration but with the
permutation gotcha: FPOP's internal SA order is depth-then-path, so the
raw snapshot would stripe horizontally across strands. The compare
script applies `inv = np.argsort(FPOP_PERM[K])` before passing to
`draw_parallel` ([parallel/compare_parallel.py:286](../parallel/compare_parallel.py#L286))
so the visible layout matches the bandit's canonical edge order.

**Joint takeaway (parallel).** This graph is a sanity check: the MDP
structure gives no decomposition advantage to FPOP, and the regret
sweep ([parallel/compare_parallel.py](../parallel/compare_parallel.py))
shows the two algorithms within paired-seed noise of each other at
every $K$. Row 1's near-mirror-symmetry is the visual confirmation
that no graph-structure effect is hiding in the mechanism.

---

## 5. The plotting pipeline in code

### 5.1 Instrumentation — `run_with_history`

Each algorithm file exposes a `run_with_history` variant that mirrors
the production loop and additionally records, at caller-specified
checkpoints, the quantity of interest:

| Module | Production loop | History variant |
|---|---|---|
| `bandit_grid.py` | `run` (L56-123) | `run_with_history` (L126-186), snapshots $= q_t$ |
| `fpop_grid.py` | `run_fpop` (L148-247) | `run_with_history` (L250-331), snapshots $= N_t$ |
| `bandit_bottleneck.py` | identical pattern | identical pattern |
| `fpop_bottleneck.py` | identical pattern | identical pattern |
| `bandit_parallel.py` | identical pattern | identical pattern |
| `fpop_parallel.py` | identical pattern | identical pattern |

The `checkpoints` kwarg is an iterable of 1-indexed rounds; when
non-`None` the variant writes `q.copy()` (EXP3) or
`np.array([Nt[sa] for sa in order])` (FPOP) to a `snapshots` dict at
every matching round.

### 5.2 Row 1 — cumulative visits

```python
# grid/compare_exp3_fpop.py:166-169
def cum_visits(chosen, P):
    onehot = np.zeros((len(chosen), P), dtype=np.int64)
    onehot[np.arange(len(chosen)), chosen] = 1
    return np.cumsum(onehot, axis=0)
```

`chosen` is the length-$T$ array of chosen-path indices; `cum_visits`
returns a $(T,P)$ staircase. The top-4 paths by `cum[-1]` are selected
for colour:
```python
# grid/compare_exp3_fpop.py:176-177
top_b = list(np.argsort(-cum_b[-1])[:TOP_K])
top_f = list(np.argsort(-cum_f[-1])[:TOP_K])
```
and plotted in `_plot_cum`:
```python
# grid/compare_exp3_fpop.py:193-207
def _plot_cum(ax, cum, top, best_idx, title):
    for k in range(P_grid):
        if k == best_idx: continue
        if k in top:
            ax.plot(tt_arr, cum[:, k], color=cmap_paths(top.index(k) % 10),
                    lw=1.6, label=f"path #{k}")
        else:
            ax.plot(tt_arr, cum[:, k], color="lightgrey", lw=0.5, zorder=1)
    ax.plot(tt_arr, cum[:, best_idx], color="black", lw=2.4,
            label=f"best-in-hindsight (#{best_idx})", zorder=5)
```
`zorder=5` forces the black comparator line on top of every coloured
line; `lw=2.4` plus contrast with grey/`tab10` makes it pop even when
it coincides with a coloured top-4 line.

### 5.3 Rows 2–3 — checkpoint snapshots

Each of the three compare scripts imports its graph's drawing helper
from [comparisons/graph_viz.py](../comparisons/graph_viz.py):

- `draw_grid(ax, edge_list, edge_vals, learned_edges, true_opt_edges, n=4, title, cbar_label)`
- `draw_bottleneck(ax, edge_list, edge_vals, learned_edges, true_opt_edges, W, title, cbar_label)`
- `draw_parallel(ax, edge_list, edge_vals, learned_edges, true_opt_edges, K, L, title, cbar_label)`

`edge_vals` is any non-negative $|E|$-array; each helper normalises
internally for its colourmap. `learned_edges` gets a gold halo,
`true_opt_edges` (the seed's best-in-hindsight comparator) gets a blue
halo, both overlaid on the base colour.

Feeding the snapshots, canonically:

```python
# grid/compare_exp3_fpop.py:219-222 (EXP3 row)
ax = fig_m.add_subplot(gs[1, j])
q_at = snap_b[tc]
learned_b = PATHS[int(np.argmax(p_hist[tc - 1]))]
draw_grid_viz(ax, edge_list, q_at.astype(float), ...)

# grid/compare_exp3_fpop.py:226-233 (FPOP row)
ax = fig_m.add_subplot(gs[2, j])
visits_at = snap_f[tc].astype(float)
vmax = max(visits_at.max(), 1.0)
learned_f = PATHS[int(fpop_path_idx[tc - 1])]
draw_grid_viz(ax, edge_list, visits_at / vmax, ...)
```

Key design choices:
- **EXP3 row feeds raw $q_e \in [0,1]$** — a real probability; colour
  scale is fixed at $[0, 1]$ across checkpoints so panels are
  directly comparable.
- **FPOP row feeds `visits/max` per-panel** — because raw counts grow
  without bound (the $T=5000$-th panel would saturate the $T/4$ panel
  to invisibility), and the *relative* concentration is what the reader
  wants to see.

For parallel, the FPOP visit array is first inverse-permuted with
`visits_at = snap_f[tc].astype(float)[inv]` before normalisation
([parallel/compare_parallel.py:286](../parallel/compare_parallel.py#L286))
so the on-figure edge layout matches the bandit's canonical
`k*L+d` order.

### 5.4 Figure layout

```python
# grid/compare_exp3_fpop.py:183-188
import matplotlib.gridspec as gridspec
gs = gridspec.GridSpec(3, 4, figure=fig_m,
                        height_ratios=[1.2, 1.0, 1.0], hspace=0.35, wspace=0.25)

ax_r1_l = fig_m.add_subplot(gs[0, 0:2])   # EXP3 cumulative visits
ax_r1_r = fig_m.add_subplot(gs[0, 2:4])   # FPOP cumulative visits
# gs[1, j] for j in 0..3 — EXP3 snapshots
# gs[2, j] for j in 0..3 — FPOP snapshots
```

Figure size is $(18, 13)$ inches at 150 dpi; `height_ratios=[1.2,1,1]`
gives row 1 slightly more vertical space so the line detail is legible.

---

## 6. Caveats & talking points for the supervisor

- **Path agreement is not required.** Under the fair adversarial
  Uniform $[0,1]$ stream the comparator is per-seed best-in-hindsight.
  EXP3 and FPOP can end up favouring *different* paths and both be
  correct; regret is still bounded in expectation.
- **Comparator equivalence under `slip=0`.** EXP3's
  `(M @ cum_losses_vec).min()` and FPOP's `exact_dp(Rc, Pt)` return
  identical numbers when transitions are deterministic. This is the
  technical reason the two regret curves can be read on the same axes.
- **Seed 0 is illustrative.** Row 1 of the mechanism figures can look
  noticeably different across seeds — the *shape* of "EXP3 fans, FPOP
  bursts" is robust, but which particular path wins is not. The
  multi-seed summary lives in Fig 1 of each `compare_*.py` script
  (mean $\pm$ std over 10/20/20 seeds).
- **Don't compare row-2 vs row-3 colour scales.** Row 2 shows a
  distribution ($q_e \in [0,1]$, fixed scale), row 3 shows visit
  counts normalised per-panel (`visits/max`, rescaled each checkpoint).
  Compare *spatial* patterns only.
- **EXP3 $\beta$ vs FPOP $\delta$ are different knobs.** $\beta$ is
  EXP3's implicit-exploration shift in the IW gain estimator; $\delta$
  is FPOP's confidence parameter that sets transition $L_1$-ball radii.
  Both happen to sit near theory-prescribed values in this
  experiment and are not swept in the mechanism figure.
- **Hyperparameter tuning honesty.** Each algorithm uses its own
  best-tuned hypers on each graph
  ([grid/compare_exp3_fpop.py:77-81](../grid/compare_exp3_fpop.py#L77-L81)
  picks different step-sizes than
  [bottleneck/compare_bottleneck.py:45-51](../bottleneck/compare_bottleneck.py#L45-L51)).
  The comparison is fair in feedback and reward, not in
  hyper-effort — but both sides were tuned independently on the same
  seed set.
