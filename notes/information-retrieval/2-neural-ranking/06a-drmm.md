# DRMM

**Guo, Fan, Ai & Croft — A Deep Relevance Matching Model for Ad-hoc Retrieval** · *CIKM 2016*

> **Why read it:** Two ways to build a neural ranker: encode the query and the document separately and compare the vectors (representation-based, like DSSM), or compare their words directly and learn from those matches (interaction-based).

---

## Two approaches to retrieval

```derivation
\mathrm{match}(T_1, T_2) & = F\big(\phi(T_1),\ \phi(T_2)\big) || || $\phi$: builds a representation from raw text. $F$: scores the pair of representations.
```

<figure>
  <img src="figures/drmm-two-approaches.svg" alt="Representation-focused models encode each text then compare; interaction-focused models compare terms first and learn from the interaction matrix">
  <figcaption>Left: encode each text, then compare the two vectors. Right: compare every term of one text with every term of the other, then learn from that grid.</figcaption>
</figure>

**1. Representation approach:** a complex network learns $\phi$ to get an informative representation of a single text; $F$ is simple.

- DSSM ([#8](06-dssm.md)): $\phi$ is a feed-forward net, $F$ is cosine similarity.
- C-DSSM: $\phi$ is a CNN, $F$ is cosine.
- ARC-I: $\phi$ is a CNN, $F$ is an MLP.
- All are "Siamese" networks: the architecture is symmetric over the two text inputs.

**2. Interaction approach:** very basic representations of $T_1$ and $T_2$ (the words, or word vectors), then a deep network learns from the interactions between the two.

- ARC-II, MatchPyramid: $F$ is a CNN over the term-by-term interaction matrix.
- DRMM is in this family.

---

## Semantic matching vs. relevance matching

Typical NLP tasks (paraphrase detection, question answering, dialog) are **semantic matching**. Ad-hoc retrieval is **relevance matching**: is this document relevant to this query? The paper pairs up what each one emphasizes:

| | semantic matching | relevance matching |
|---|---|---|
| **what counts as a match** | semantic similarity / relatedness over exact term matches | exact term matches are often more important than close semantic matches |
| **how the pieces combine** | compositional meaning: the whole sentence describes the match, beyond the individual words | query term importance: queries are short, documents are long, and some query terms matter far more than others |
| **where the match happens** | global: the two texts are matched as a whole | diverse: sometimes only one chunk of a long document is relevant |

> [!NOTE]
> **What "global matching" adds beyond the first two.** The first two rows are about *what* counts as a match. This row is about *where* it has to happen. Two sentences are paraphrases only if their whole meanings agree; a good answer has to fully answer the question. Both texts are short and on one topic, so the whole of each must match. Retrieval is the opposite: a 5,000-word document can be relevant because one section matches, which is BM25's **scope hypothesis** ([#1](../1-foundations/01-bm25.md)).

> [!INTUITION]
> Existing representation approaches like DSSM are a better fit for semantic matching. They collapse exact terms into a single compositional representation before comparing, so the exact-match signal is gone by the time $F$ runs.

---

## Deep Relevance Matching Model

The architecture works **one query term at a time**. For each query term: compare it with every document term, summarize those comparisons as a histogram, and score that histogram with a small network. Then combine the per-term scores, weighting important terms more.

<figure>
  <img src="figures/drmm-arch.svg" alt="DRMM for the query bitcoin news: per-term matching histograms, a shared feed-forward network, and IDF-based term gates feeding a weighted sum">
  <figcaption>Query "bitcoin news" (histograms are illustrative). Each query term gets its own histogram and score z; the same network scores every term; the gates decide how much each score counts.</figcaption>
</figure>

```derivation
q & = \{w_1^{(q)}, \dots, w_M^{(q)}\} || || [!NOTE] term vectors :: Query and doc are variable-length sets of term vectors from word2vec, trained ahead of time and kept fixed. The paper's reasons: good term vectors need lots of unlabeled text (more than relevance labels provide), and fixing them keeps the model small. Swapping in BERT's contextual vectors is a natural upgrade; CEDR (MacAvaney et al., 2019) did exactly that for DRMM.
d & = \{w_1^{(d)}, \dots, w_N^{(d)}\} || || $N$ changes from document to document
z_i^{(0)} & = h\big(w_i^{(q)} \otimes d\big), \quad i = 1, \dots, M || || $\otimes$: cosine with **every** doc term; $h$: histogram (next section)
z_i^{(l)} & = \tanh\big(W^{(l)} z_i^{(l-1)} + b^{(l)}\big), \quad l = 1, \dots, L || || [!INTUITION] shared weights :: The same $W^{(l)}, b^{(l)}$ score every query term. It learns one thing: what a good match histogram looks like. That works for any number of query terms.
s & = \sum_{i=1}^{M} g_i\, z_i^{(L)} || || final score: per-term scores, weighted by the **term gates** $g_i$
```

> [!NOTE]
> **What is word2vec?** A way to learn a dense vector (e.g. 300 numbers) for every word from unlabeled text (Mikolov et al., 2013). A shallow network is trained to predict a word from the words around it (CBOW), or the surrounding words from the word (skip-gram). Words used in similar contexts end up with similar vectors, so the cosine between "car" and "truck" is high and between "car" and "injunction" is near zero. That cosine is what DRMM's interactions measure. Each word gets **one** vector regardless of context, so "bank" means the same thing next to "river" and next to "account".

### Local interactions → matching histogram

For one query term, the cosines with the document's terms are a list of $N$ numbers in $[-1, 1]$, and $N$ changes from document to document. A network needs a fixed-size input, so DRMM summarizes the list by **match strength**:

1. Compute the cosine between the query term and every document term.
2. Split $[-1, 1]$ into fixed bins. An exact match (cosine = 1) gets its **own bin**.
3. Count how many document terms fall into each bin.

<figure>
  <img src="figures/drmm-histogram.svg" alt="For query term car, cosine with each document term is counted into five strength bins, giving the histogram 0, 1, 3, 1, 1">
  <figcaption>The paper's example, with bin width 0.5. "car" matches itself exactly (1), "truck" strongly (0.7), three words weakly, one slightly negatively. Word order in the document plays no role.</figcaption>
</figure>

Three ways to turn the counts into the network's input:

- **Count (CH):** the raw counts, as above.
- **Normalized (NH):** counts divided by the total, so each bin is a fraction. This keeps the relative mix of match strengths and drops document length.
- **Log count (LCH):** log of each count. It shrinks the range, and lets the network learn multiplicative relationships more easily.

> [!INTUITION]
> **Why a histogram instead of the full interaction matrix.** Earlier interaction models keep the query × document grid in order, like an image, and run a CNN over it:
>
> | | interaction matrix + CNN (ARC-II, MatchPyramid) | matching histogram (DRMM) |
> |---|---|---|
> | keeps | **where** each match happened | **how strong** each match was |
> | exact matches | mixed in with similar ones | their own bin |
> | documents of different lengths | zero-padding, which adds fake signal to short docs | counts: fixed size with no padding |
> | fits | global matching | diverse matching: the relevant part can be anywhere |

### Term gating network

```derivation
g_i & = \frac{\exp\big(w_g \cdot x_i^{(q)}\big)}{\sum_{j=1}^{M} \exp\big(w_g \cdot x_j^{(q)}\big)} || || softmax over the query's terms: the weights sum to 1
x_i^{(q)} & = \text{term vector} || || **TV**: $w_g$ is a weight vector
x_i^{(q)} & = \mathrm{idf}_i || || [!INTUITION] IDF gate :: $w_g$ is a single number, so $g_i \propto \exp(w_g \cdot \mathrm{idf}_i)$. For "bitcoin news", the rare term "bitcoin" gets most of the weight: a document about other aspects of bitcoin beats one about other news.
```

> [!INTUITION]
> **DRMM looks a lot like a learned BM25.** Both score each query term separately and add the scores up, with rare terms weighted more (IDF gate ↔ IDF). The exact-match bin is the term frequency, and the matching network learns how the score grows with it, much like BM25's saturation curve. DRMM adds soft matches ("truck" for "car") through the other bins.

---

## Training

```derivation
\mathcal{L}(q, d^+, d^-; \Theta) & = \max\big(0,\ 1 - s(q, d^+) + s(q, d^-)\big) || || pairwise hinge loss: $d^+$ should outscore $d^-$ by a margin of 1; [hinge loss](../../classical-ml/04-svm.md)
\Theta & = \{\text{matching-network weights},\ \text{gating weights}\} || || term vectors stay fixed
```

- **Training data:** triples $(q, d^+, d^-)$ where $d^+$ should rank above $d^-$ for query $q$. Retrieval is a ranking problem, so the loss compares pairs, like RankNet ([#2](../1-foundations/02-lambdamart.md)).
- **Optimization:** standard backpropagation, with mini-batch SGD using Adagrad (batches of 20).
- **Regularization:** early stopping.

---

## Takeaways

- **Two families of neural rankers:** representation-focused (encode each text, then compare) and interaction-focused (compare terms first, then learn from the matches).
- **Ad-hoc retrieval is relevance matching:** exact matches, query term importance, and a relevant passage that can be anywhere in a long document.
- **DRMM:** for each query term, a histogram of match strengths; a shared feed-forward network scores it; an IDF-based gate weights the per-term scores; trained with a pairwise hinge loss.
- **Histograms throw away position on purpose,** and keep exact matches separate from similar ones.

## Open questions

- With contextual embeddings in place of word2vec, how much of DRMM's hand-designed structure still helps? Cross-encoders ([#10](07-bert-reranking.md)) drop it entirely.
- The histogram also discards proximity: whether the query terms appear near each other. When does that matter?

---

## Good questions

<details class="q">
<summary>What's the trade-off between representation-based and interaction-based models?</summary>

Representation-based models encode the document without seeing the query, so every document vector can be computed once, offline, and search is a fast vector comparison. The cost is that term-level detail, including exact matches, is squeezed into one vector before comparison. Interaction-based models keep that detail, but must process every (query, document) pair at query time, so in practice they re-rank a short candidate list.

</details>

<details class="q">
<summary>What does "global matching" add beyond semantic similarity and compositional meaning?</summary>

It says where the match must happen. In paraphrase or QA, the two short texts have to agree as a whole. In retrieval, a long document can be relevant because of one passage, so the model has to find a match anywhere in the document.

</details>

<details class="q">
<summary>Why summarize the matches as a histogram instead of keeping the interaction matrix?</summary>

The matrix keeps positions, and a CNN over it learns positional patterns. That suits short texts that match as a whole, but in a long document the relevant part can be anywhere. A histogram keeps only how many document terms match at each strength. It's the same size for every document, needs no padding, and gives exact matches their own bin.

</details>

<details class="q">
<summary>Why give exact matches their own bin?</summary>

An exact match is the strongest relevance signal in ad-hoc retrieval; BM25 works on exact matches alone. With its own bin, the network can learn a separate, larger weight for it. Mixed into the [0.5, 1) bin, it would count the same as a merely similar word.

</details>

<details class="q">
<summary>How is DRMM related to BM25?</summary>

Both add up one score per query term, weighted by how rare the term is (DRMM's IDF gate). The exact-match bin count is the term frequency, and the matching network learns how the score should grow with it, which plays the role of BM25's saturation. DRMM's extra bins let similar words like "truck" for "car" add partial credit.

</details>

<details class="q">
<summary>Why share the matching network's weights across query terms?</summary>

The network's job is the same for every term: decide how good a match histogram looks. Sharing the weights handles queries of any length, and keeps the parameter count small. That matters when the relevance labels available for training are limited.

</details>
