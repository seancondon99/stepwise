# Unbiased Learning-to-Rank

**Joachims, Swaminathan & Schnabel — Unbiased Learning-to-Rank with Biased Feedback** · *WSDM 2017*

> **Why read it:** Reweight each click by 1/propensity.

**Companion reading:**

- Wang et al. (Google) — Position Bias Estimation for Unbiased Learning to Rank in Personal Search (WSDM 2018): estimating propensities without hurting users through randomization

---

## The IPS risk

The main result: train on clicks, but count each click $1 / p_r$ times, where $p_r$ is the chance a user even **looked at** rank $r$. The training objective is then an unbiased estimate of the true ranking loss.

$$
\boxed{\;\hat R_{\text{IPS}}(S) = \frac{1}{n} \sum_{i=1}^{n} \sum_{y :\, c_i(y) = 1} \frac{\mathrm{rank}\big(y \mid S(x_i)\big)}{p_{\mathrm{rank}(y \mid \bar{\mathbf{y}}_i)}}\;}
$$

- $c_i(y) = 1$: doc $y$ was clicked for query instance $x_i$.
- $\mathrm{rank}(y \mid S(x_i))$: where the **new** ranker $S$ puts that doc (lower = better).
- $p_{\mathrm{rank}(y \mid \bar{\mathbf{y}}_i)}$: examination probability at the rank where it was **shown**.

---

## Why existing approaches fall short

Implicit feedback is cheap and plentiful, but heavily biased:

| approach | problem |
|---|---|
| click = relevant, no click = irrelevant | **position bias**: the shown order decides what gets clicked |
| clicks as preferences ([Click > Skip Above](03-clickthrough.md)) | only infers "lower beats higher", so learners **tend to reverse** the shown order |
| probabilistic click models | need the **same query many times**: infeasible for tail queries |
| randomize what's shown (online / bandit LTR) | degrades results for **real users** while collecting data |

> [!NOTE]
> **Why do click models need repeated queries?** A click model explains clicks with a hidden relevance parameter per *(query, doc)* pair, e.g. the DBN in the companion reading. One impression gives one click or no-click, which can't tell "not looked at" from "not relevant". You need many impressions of the same pair, at different positions, to separate the two. Tail queries never get that many. IPS uses the click model differently: only to get a **per-position** propensity, shared across all queries. The ranker itself learns from features, so it generalizes to queries seen once.

---

## Two camps for handling bias

### 1. Don't touch collection; interpret clicks carefully

Assume a model of how users interact with results, then learn from the data in a way that accounts for it.

- **Cascade model:** users scan down the list in order and click the first relevant doc. Under it, clicked-vs-skipped preferences are valid, which lowers some biases.
- **Click models** (cascade, DBN, ...): trained to maximize the likelihood of observed clicks.

> [!NOTE]
> **"Separating click prediction from LTR."** A click model is trained to **predict clicks** well; how good a ranker you then get from its relevance estimates is an afterthought. This paper splits the two jobs: (1) a click model only estimates **propensities** (how likely was this position seen?), (2) the LTR objective directly optimizes **ranking quality**, weighted by those propensities. Any better click model can be plugged into step 1 without changing step 2.

### 2. Intervene: randomize what's shown

If the system randomizes what users see, position stops being correlated with relevance, and clicks become unbiased by design.

| method | what's randomized | what you get |
|---|---|---|
| **uniform randomization** | the whole ranking, for some queries | unbiased per-doc relevance; very costly to users |
| **swap adjacent pairs** (Raman & Joachims) | randomly swap neighbors | the two get ~equal attention, so a click on the lower one is a reliable pairwise preference |
| **randomized interleaving** | merge two rankers' results (#5) | which of two rankers users prefer |
| **dueling bandits** (Yue & Joachims 2009) | serve a randomly perturbed ranker $w + \delta u$, interleaved with the current $w$ | online gradient step: if the perturbation wins, move $w$ toward it |
| **multileave gradient descent** (Schuth et al. 2016) | many perturbations at once, multileaved | the same, with fewer user interactions |
| **batch learning from bandit feedback** (Swaminathan & Joachims 2015) | log a stochastic ranker's choices **and their probabilities** | learn offline with IPS, using the logged probabilities |

> [!PROBLEM]
> Randomization lowers ranking quality while data is collected, and a non-deterministic ranker adds bookkeeping overhead.

> [!INTUITION]
> **Where this paper sits.** Bandit feedback uses IPS with propensities the **system** created by randomizing. This paper uses IPS with propensities that come from the **user's** examination behavior, so the system can stay deterministic. Randomization is needed only for a small pilot to estimate the propensities.

---

## Full-info vs. partial-info LTR

```derivation
R(S) & = \int \Delta\big(S(x) \mid x\big)\, dP(x) || 1 || full info: $\mathrm{rel}(x, y)$ known for every doc
\hat R(S) & = \frac{1}{|X|} \sum_{x_i \in X} \Delta\big(S(x_i) \mid x_i\big) || || [!PROBLEM] expert labels :: Expensive and doesn't scale. Only a pool of docs gets judged and the rest are assumed irrelevant (**pooling bias**). And one $\mathrm{rel}(x, y)$ has to average over every intent behind the query string.
\Delta(\mathbf{y} \mid x_i, r_i) & = \sum_{y \in \mathbf{y}} \mathrm{rank}(y \mid \mathbf{y}) \cdot r_i(y) || 2 || sum of the ranks of relevant docs; $r_i(y) \in \{0, 1\}$
R(S) & = \int \Delta\big(S(x) \mid x, r\big)\, dP(x, r) || 3 || [!NOTE] partial info :: A query **instance** $x_i$ = one user asking one query, with that user's own relevances $r_i(y)$. Across instances of the same string, this naturally covers the spread of intents.
o_i & \sim P(o \mid x_i, \bar{\mathbf{y}}_i, r_i) || || [!PROBLEM] not missing at random :: $o_i$ marks which relevances were revealed, given the shown ranking $\bar{\mathbf{y}}_i$. We mostly see feedback on the top of the shown list: the missing labels are missing *because of* the ranking.
Q_i(y) & \equiv Q\big(o_i(y) = 1 \mid x_i, \bar{\mathbf{y}}_i, r_i\big) || || **propensity** of observing $r_i(y)$
```

---

## The IPS estimator

```derivation
\hat\Delta_{\text{IPS}}(\mathbf{y} \mid x_i, \bar{\mathbf{y}}_i, o_i) & = \sum_{y :\, o_i(y) = 1} \frac{\mathrm{rank}(y \mid \mathbf{y}) \cdot r_i(y)}{Q\big(o_i(y) = 1 \mid x_i, \bar{\mathbf{y}}_i, r_i\big)} || || score **any** new ranking $\mathbf{y}$ from feedback on $\bar{\mathbf{y}}_i$
& = \sum_{\substack{y :\, o_i(y) = 1 \\ r_i(y) = 1}} \frac{\mathrm{rank}(y \mid \mathbf{y})}{Q\big(o_i(y) = 1 \mid x_i, \bar{\mathbf{y}}_i, r_i\big)} || || only observed **and relevant** docs (= clicks) contribute
\mathbb{E}_{o_i}\big[\hat\Delta_{\text{IPS}}\big] & = \sum_{y \in \mathbf{y}} \frac{\mathbb{E}[o_i(y)] \cdot \mathrm{rank}(y \mid \mathbf{y}) \cdot r_i(y)}{Q(o_i(y) = 1 \mid \cdot)} || || linearity of expectation
& = \sum_{y \in \mathbf{y}} \mathrm{rank}(y \mid \mathbf{y})\, r_i(y) = \Delta(\mathbf{y} \mid x_i, r_i) || || [!ASSUMPTION] Q > 0 :: Unbiased as long as every **relevant** doc has a nonzero chance of being observed (irrelevant ones don't matter), and $Q$ depends only on observable information (unconfoundedness).
\hat S & = \arg\min_{S}\ \hat R_{\text{IPS}}(S) || 4 || ERM on the propensity-weighted risk: consistent as $n \to \infty$
```

### Why don't we need any irrelevant examples?

> [!INTUITION]
> **The loss only counts relevant docs.** $\Delta$ is "add up where the relevant docs landed". An irrelevant doc adds nothing directly. It only hurts by sitting *above* a relevant doc, and that's already counted in the relevant doc's rank. To score a new ranking you need two things: which docs are relevant, and where the new ranking puts them. The irrelevant docs come for free, because the new ranking's $\mathrm{rank}(y)$ counts every doc above $y$, relevant or not.
>
> **The catch: we don't see every relevant doc.** A relevant doc shown at rank 8 is looked at, say, 1/8 as often as one at rank 1. So each click at rank 8 stands in for 8 relevant docs shown there: the click we saw, plus about 7 equally relevant ones nobody looked at. Counting it 8 times restores the true total, like a survey that up-weights groups it under-samples.
>
> **So a missing click is never treated as "irrelevant".** It just isn't counted, and the up-weighted clicks make up for it on average.

<figure>
  <img src="figures/ulr-ips-bars.svg" alt="Raw clicks fall off with rank; IPS-weighted clicks are flat at the true count">
  <figcaption>Simulation: 500 relevant docs shown at each rank, examined with p = 1/rank. Raw clicks make deep docs look far less relevant. Weighting each click by 1/p recovers ~500 at every rank, but noisier deeper down, where a few clicks carry big weights.</figcaption>
</figure>

---

## Position-based propensity model

Where do $o_i$ and $Q$ come from in a click log?

```derivation
P(c_y = 1) & = P(e_y = 1) \cdot P(c_y = 1 \mid e_y = 1, r_y) || || doc $y$: examined × clicked-if-examined
P(e_y = 1) & = p_{\mathrm{rank}(y \mid \bar{\mathbf{y}})} || || [!ASSUMPTION] position only :: Examination depends only on rank: one number $p_r$ per position, as in the [eye-tracking study](03-clickthrough.md).
c_y = 1 & \Leftrightarrow e_y = 1 \,\wedge\, r_y = 1 || || [!ASSUMPTION] noise-free clicks :: Users click if and only if they examined the result and it's relevant. Relaxed below.
\Rightarrow\ Q(o_y = 1 \mid \cdot) & = p_{\mathrm{rank}(y \mid \bar{\mathbf{y}})} || || examined = observed; plug into (4) to get the boxed risk (5)
```

---

## Click noise

Relax noise-free clicks: users click relevant results with probability $\epsilon_+$, irrelevant ones with $\epsilon_-$, where $1 \geq \epsilon_+ > \epsilon_- \geq 0$.

```derivation
\mathbb{E}\big[\hat R(S_1) - \hat R(S_2)\big] & = \mathbb{E}\Big[ \sum_y \delta_y\, P(c_y = 1 \mid o_y = 1, r_y) \Big] || || $\delta_y$ = rank of $y$ under $S_1$ minus under $S_2$; the propensities cancel
& = \mathbb{E}\Big[ \sum_y \delta_y\, \big( \epsilon_+ r_y + \epsilon_- (1 - r_y) \big) \Big] || || plug in the noise model
& = (\epsilon_+ - \epsilon_-)\; \mathbb{E}\Big[ \sum_y \delta_y\, r_y \Big] || || [!INTUITION] noise cancels :: $\sum_y \delta_y = 0$: both rankings use the same positions $1 \dots n$, so the noisy clicks, spread over all docs, add the same amount to every ranking.
& = (\epsilon_+ - \epsilon_-)\, \big( R(S_1) - R(S_2) \big) || || $\epsilon_+ - \epsilon_- > 0$ only rescales
\arg\min_S\ \mathbb{E}\big[\hat R_{\text{IPS}}(S)\big] & = \arg\min_S\ R(S) || 6 || biased estimate, same winner
```

---

## Estimating the propensities

```derivation
\mathrm{CTR}(y' \text{ at rank } k) & = p_k \cdot P(c = 1 \mid e = 1) || || $y'$: the doc normally at landmark rank $k$
\mathrm{CTR}(y' \text{ swapped to rank } r) & = p_r \cdot P(c = 1 \mid e = 1) || || same doc: second factor unchanged
\Rightarrow\ \frac{\mathrm{CTR}(\text{rank } r)}{\mathrm{CTR}(\text{rank } k)} & = \frac{p_r}{p_k} || || [!INTUITION] only ratios matter :: Scaling every $p_r$ by the same constant doesn't change which ranker the IPS risk prefers, so relative propensities are enough.
```

<figure>
  <img src="figures/ulr-swap.svg" alt="Swap experiment: the top doc moved to rank 4; the ratio of its click-through rates estimates p4 over p1">
  <figcaption>Much cheaper than randomizing the whole ranking, and only needed on a small slice of traffic. The training clicks themselves need no intervention.</figcaption>
</figure>

---

## Propensity SVM-Rank

Each click $j$ (query $x_j$, clicked doc $y_j$, propensity $q_j$) is one training example. $Y_j$ is the candidate set (a few hundred docs from a first-stage ranker).

```derivation
\hat w & = \arg\min_{w,\, \xi}\ \tfrac12 \lVert w \rVert^2 + \frac{C}{n} \sum_{j=1}^{n} \frac{1}{q_j} \sum_{y \in Y_j} \xi_{jy} || || [!INTUITION] clicked beats everything :: Each click says "this doc should beat every other candidate", weighted by $1/q_j$. Non-clicked docs aren't labeled irrelevant; they're just what the clicked doc should outrank.
\text{s.t.} & \quad s_{y_j} - s_y \geq 1 - \xi_{jy}, \quad \xi_{jy} \geq 0 || || $s_y = w \cdot \phi(x_j, y)$, for all $y \in Y_j \setminus \{y_j\}$
\mathrm{rank}(y_j) - 1 & = \sum_{y \neq y_j} \mathbb{1}[s_y > s_{y_j}] \leq \sum_{y \neq y_j} \xi_{jy} || || slacks bound the rank, so this minimizes a bound on (5); [hinge loss](../../classical-ml/04-svm.md)
\hat R_{\text{CIPS}}(S) & = \frac{1}{n} \sum_{i} \sum_{y :\, c_i(y) = 1} \frac{\mathrm{rank}(y \mid S(x_i))}{\max\{\tau,\ p_{\mathrm{rank}(y \mid \bar{\mathbf{y}}_i)}\}} || || [!PROBLEM] variance :: Tiny propensities mean huge weights: a few lucky deep clicks dominate. **Clipping** at $\tau$ trades a little bias for less variance. $\tau = 1$ is the naive method.
```

**Naive SVM-Rank** = the same with every $q_j = 1$: it ignores position bias.

---

## Results

**Synthetic:** Yahoo! LTR Challenge (set 1), ratings 3–4 = relevant. Clicks are simulated on rankings from a weak "production" ranker, with $p_r = (1/r)^\eta$. Default $\eta = 1$, $\epsilon_+ = 1$, $\epsilon_- = 0.1$: about 33% of clicks are on irrelevant docs, and rank 10 is examined 10% of the time.

- **More clicks:** Propensity SVM-Rank keeps improving toward the skyline (SVM-Rank on all expert labels, no noise). Naive SVM-Rank is **flat**: its error is bias, which more data doesn't shrink.
- **Small data:** naive wins at first (IPS has higher variance). Clipping helps there.
- **Stronger bias** ($\eta$ from 0 to 2): the gap grows. 5× more data helps the propensity version, not naive.
- **More noise** ($\epsilon_-$ up to 0.3, so 59.8% of clicks are on irrelevant docs): the propensity version stays well ahead.
- **Wrong propensities** (true $\eta = 1$): **overestimating** small propensities (assumed $\eta < 1$) still beats naive. **Underestimating** them (assumed $\eta$ well above 1) can be worse than naive.

**Real search engine** (scientific articles): 21 days of clicks, propensities from a 7-day swap experiment (landmark $k = 1$, smallest $p_r \approx 0.12$). Online interleaving:

| Propensity SVM-Rank vs. | wins | losses | ties | p |
|---|:-:|:-:|:-:|:-:|
| hand-tuned production ranker | 87 | 48 | 83 | 0.001 |
| Naive SVM-Rank | 95 | 60 | 102 | 0.006 |

---

## Takeaways

- **Clicks are a sample, not a census:** reweight each click by $1/p$ of it being seen, and the training objective becomes unbiased.
- **Only clicks are needed:** for a loss that sums over relevant docs, non-clicks never have to be labeled as negatives.
- **Bias vs. variance:** naive learning has bias that more data won't fix. IPS has variance that more data (or clipping) will.
- **Click models become propensity estimators:** a per-position $p_r$, shared across queries, so tail queries work.
- **Cheap propensities:** swap one result to another rank on a slice of traffic; CTR ratios give $p_r / p_k$.
- **Robust:** to click noise (same argmin) and to propensities that are too large; not to propensities that are too small.

## Open questions

- Position-only examination ignores **trust bias** (clicks depend on rank even after examination) and **context** (a relevant doc above reduces attention below). The paper says both can be added to the propensity model.
- Can propensities be estimated without any intervention? (Wang et al. 2018, the companion reading; intervention harvesting from logs of several rankers.)
- The paper uses an SVM. How do you do this for LambdaMART ([#2](02-lambdamart.md)) or listwise losses?

---

## Good questions

<details class="q">
<summary>Why doesn't more click data fix naive training?</summary>

Naive training learns "what gets clicked", which mostly means "what was shown at the top". That's bias, and it converges to the wrong answer no matter how much data you add. IPS swaps that bias for variance, which more data does shrink.

</details>

<details class="q">
<summary>How can IPS learn without any negative examples?</summary>

The loss is the sum of the ranks where relevant docs land, so only relevant docs need to be found. The other docs show up only as the competition a clicked doc must beat. A missing click isn't called irrelevant; the up-weighted clicks make up for the relevant docs nobody looked at.

</details>

<details class="q">
<summary>What goes wrong when propensities are tiny?</summary>

A click at a rank with p = 0.01 counts 100 times, so a handful of lucky deep clicks can dominate training. That's high variance. Clipping the propensity at some floor τ caps the weights, at the cost of a little bias.

</details>

<details class="q">
<summary>Why is overestimating propensities safer than underestimating them?</summary>

Overestimating makes the weights smaller, which slides toward the naive method: somewhat biased, but stable. Underestimating blows up the weights on deep clicks, so the learner over-promotes whatever happened to be clicked low in the list.

</details>

<details class="q">
<summary>How is this different from fitting a click model to get relevance labels?</summary>

A click model estimates a relevance number per (query, doc) pair, which needs that pair to be shown many times. Here the click model only provides a per-position propensity, shared by every query, and the ranker learns from features. So one impression of a tail query is still a usable training example.

</details>

<details class="q">
<summary>Why does the swap experiment identify the propensities?</summary>

The same doc is shown at two positions, so its relevance and its click-if-seen rate don't change. The only thing that changes is how likely it is to be looked at, so the ratio of its click-through rates is the ratio of the examination probabilities.

</details>
