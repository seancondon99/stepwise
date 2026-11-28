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
c_y = 1 & \Leftrightarrow e_y = 1 \,\wedge\, r_y = 1 || || [!ASSUMPTION] noise-free clicks :: Users click if and only if they examined the result and it's relevant. Relaxed in the next section.
\Rightarrow\ Q(o_y = 1 \mid \cdot) & = p_{\mathrm{rank}(y \mid \bar{\mathbf{y}})} || || examined = observed; plug into (4) to get the boxed risk (5)
```

---

## Click noise

Real clicks are noisy. Users click an examined relevant result with probability $\epsilon_+$ and an examined irrelevant one with probability $\epsilon_-$, where $1 \geq \epsilon_+ > \epsilon_- \geq 0$. Equivalently, users still click deterministically, but on a noise-corrupted relevance $\tilde r$. Examination works as before, and a click still means the result was observed.

```derivation
\mathbb{E}\big[\hat R(S_1) - \hat R(S_2)\big] & = \mathbb{E}\Big[ \sum_y \delta_y\, P(c_y = 1 \mid o_y = 1, r_y) \Big] || || $\delta_y$ = rank of $y$ under $S_1$ minus under $S_2$; the propensities cancel
& = \mathbb{E}\Big[ \sum_y \delta_y\, \big( \epsilon_+ r_y + \epsilon_- (1 - r_y) \big) \Big] || || plug in the noise model
& = (\epsilon_+ - \epsilon_-)\; \mathbb{E}\Big[ \sum_y \delta_y\, r_y \Big] || || [!INTUITION] noise cancels :: $\sum_y \delta_y = 0$: both rankings use the same positions $1 \dots n$. Noisy clicks land on docs regardless of relevance, so they add the same amount to every ranking's estimate.
& = (\epsilon_+ - \epsilon_-)\, \big( R(S_1) - R(S_2) \big) || || $\epsilon_+ - \epsilon_- > 0$ only rescales
\arg\min_S\ \mathbb{E}\big[\hat R_{\text{IPS}}(S)\big] & = \arg\min_S\ R(S) || 6 || [!NOTE] still consistent :: With noise, $\mathbb{E}[\hat R_{\text{IPS}}(S)] \neq R(S)$. The bias preserves the order of systems, so with enough data ERM still finds the best ranker.
```

---

## Other biases and propensity models

The position-based model is about the simplest propensity model possible. The paper sketches how to extend it (section 5.4):

| bias | what changes in the propensity model |
|---|---|
| **trust bias** ([Joachims 2005](03-clickthrough.md)) | clicking after examination also depends on rank: $P(c = 1 \mid r, e = 1, \mathrm{rank}(y \mid \bar{\mathbf{y}}))$. The authors say they tried this; details omitted |
| **saliency** (attractive or eye-catching results) | replace the per-rank $p_r$ with a regression function of the result |
| **context** (cascade and other click models) | any click model works if it can give the probability that a **clicked** doc was observed, computed after the fact |

> [!INTUITION]
> **A propensity model needs much less than a full click model.** It only has to produce propensities for the clicked (observed and relevant) docs. It can also condition on everything revealed in that session, such as the other clicks, so relevance never has to be inferred as a hidden variable.

The same framework also covers explicit feedback, e.g. star ratings, where the propensity is the chance a user chose to rate an item. There, which ratings were revealed ($o_i$) is fully known.

---

## Takeaways

- **Reweighting:** each click counts $1/p$ times, where $p$ is the chance its position was seen. The training objective is then unbiased.
- **Only clicks are needed:** for a loss that sums over relevant docs, non-clicks never have to be labeled as negatives.
- **Click models become propensity estimators:** a per-position $p_r$, shared across queries, so tail queries work.
- **Click noise:** it biases the estimate, but every ranking is shifted by the same amount, so the best ranker stays the same.
- **No randomization while serving:** the propensities come from user behavior, so the system can keep showing its best ranking.

## Open questions

- The paper only sketches the trust-bias, saliency and context extensions. How much do they change the learned ranker in practice?
- How do you plug this weighting into LambdaMART ([#2](02-lambdamart.md))?

---

## Good questions

<details class="q">
<summary>How can IPS learn without any negative examples?</summary>

The loss is the sum of the ranks where relevant docs land, so only relevant docs need to be found. The other docs show up only as the competition a clicked doc must beat. A missing click isn't called irrelevant; the up-weighted clicks make up for the relevant docs nobody looked at.

</details>

<details class="q">
<summary>Why only require a nonzero propensity for relevant docs?</summary>

Irrelevant docs add nothing to the loss whether they're seen or not, so it doesn't matter if some are never observed. A relevant doc that can never be seen, though, is missing from every estimate, and no reweighting can bring it back.

</details>

<details class="q">
<summary>What goes wrong when propensities are tiny?</summary>

A click at a rank with p = 0.01 counts 100 times, so a handful of lucky deep clicks can dominate. The estimate is still unbiased on average, but it has high variance.

</details>

<details class="q">
<summary>How is this different from fitting a click model to get relevance labels?</summary>

A click model estimates a relevance number per (query, doc) pair, which needs that pair to be shown many times. Here the click model only provides a per-position propensity, shared by every query, and the ranker learns from features. So one impression of a tail query is still a usable training example.

</details>

<details class="q">
<summary>Why doesn't click noise change which ranker IPS picks?</summary>

Random clicks on irrelevant docs hit docs regardless of relevance. Moving docs around doesn't change the total of their ranks, so these clicks add the same amount to every ranking's score. What's left is the signal from relevant docs, scaled down by ε₊ − ε₋, which shrinks the differences between rankers without reordering them.

</details>
