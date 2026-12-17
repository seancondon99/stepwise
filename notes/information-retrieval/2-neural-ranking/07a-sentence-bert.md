# Sentence-BERT

**Reimers & Gurevych — Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks** · *EMNLP 2019*

> **Why read it:** Turning BERT into a bi-encoder.

---

## The idea

SBERT extends BERT for semantic textual similarity so that the similarity of two texts (e.g. query ↔ document) can be computed with a **cosine between two vectors**. In other words, it turns a cross-encoder into a bi-encoder.

```derivation
\#\text{BERT passes (cross-encoder)} & = \tfrac{n(n-1)}{2} || || every pair: 49,995,000 for $n = 10{,}000$, about 65 hours on a V100 GPU
\#\text{BERT passes (bi-encoder)} & = n || || each sentence once: 10,000 passes (≈ 5 s), then cosines between vectors (≈ 0.01 s)
```

<figure>
  <img src="figures/sbert-cost.svg" alt="BERT passes needed to compare all pairs: n(n-1)/2 for a cross-encoder versus n for a bi-encoder">
  <figcaption>Finding the most similar pair among n sentences. The bi-encoder's vectors can also go into a nearest-neighbor index, so a new query needs one BERT pass plus a fast lookup.</figcaption>
</figure>

---

## Naive BERT embeddings

The naive approach: take pretrained BERT without fine-tuning, run the query and the document through it **separately**, and use either the average of the output layer or the `[CLS]` output as the vector. This underperforms; it's worse than averaging GloVe embeddings.

| sentence vector (no fine-tuning) | avg. Spearman ρ × 100 on 7 STS tasks |
|---|:-:|
| BERT `[CLS]` output | 29.19 |
| average of BERT output vectors | 54.81 |
| average of GloVe word vectors | 61.32 |
| *SBERT (BERT-base, fine-tuned on NLI)* | *74.89* |

> [!NOTE]
> **What are GloVe embeddings?** Word vectors, like word2vec ([DRMM note](06a-drmm.md)): one fixed vector per word, learned from unlabeled text (Pennington, Socher & Manning, 2014). GloVe fits them directly to the corpus's word co-occurrence counts, so that $w_i \cdot \tilde w_j + b_i + \tilde b_j \approx \log X_{ij}$, where $X_{ij}$ counts how often words $i$ and $j$ appear near each other. That's a learned factorization of the co-occurrence matrix, close in spirit to LSA ([#8](06-dssm.md)). "Averaging GloVe embeddings" means a sentence's vector is the mean of its word vectors: crude, ignores word order, and still a strong baseline.

> [!INTUITION]
> **Why raw BERT vectors compare poorly.** Nothing in BERT's pretraining asks for sentence vectors whose cosine means "similar meaning". The `[CLS]` output was trained to feed a classifier for next-sentence prediction, and the token outputs to predict masked words. Cosine treats every dimension equally, so a vector that's useful to a trained classifier can still be poor for cosine comparisons.

---

## Standard BERT (cross-encoder)

```derivation
\text{input} & = \texttt{[CLS]}\ \text{sentence 1}\ \texttt{[SEP]}\ \text{sentence 2}\ \texttt{[SEP]} || || both sentences in one input
\text{score} & = \mathrm{regression}\big(\mathrm{BERT}(\text{input})\big) || || 24 layers of multi-head attention (BERT-Large), then a regression head
```

This does very well on **semantic textual similarity** (STS) tasks: rate how similar two sentences are in meaning, on a 0–5 scale. The catch is the cost above: every pair needs its own pass.

---

## SBERT (bi-encoder)

<figure>
  <img src="figures/sbert-arch.svg" alt="Left: BERT cross-encoder reads both sentences together. Right: SBERT encodes each sentence separately with shared weights, pools to u and v, and compares by cosine">
  <figcaption>Left: the standard cross-encoder. Right: SBERT runs each sentence through the same BERT, pools the outputs into one vector, and compares vectors by cosine.</figcaption>
</figure>

```derivation
u & = \mathrm{pool}\big(\mathrm{BERT}(\texttt{[CLS]}\ \text{sentence A})\big) || || [!NOTE] pooling :: Turns the per-token outputs into one fixed-size vector. Options: **mean** of all output vectors (the default), the `[CLS]` output, or an element-wise max.
v & = \mathrm{pool}\big(\mathrm{BERT}(\texttt{[CLS]}\ \text{sentence B})\big) || || [!INTUITION] siamese :: The two BERTs share all their weights, so both sentences land in the same vector space. It's the same two-tower shape as DSSM ([#8](06-dssm.md)), with BERT as the tower.
\mathrm{sim}(A, B) & = \cos(u, v) || || at inference: only $u$, $v$ and a cosine
```

---

## Training objectives

The only other big difference: SBERT is **fine-tuned** with an objective that pulls similar sentence pairs together and pushes dissimilar ones apart. The paper uses one of three, depending on the training data:

```derivation
o & = \mathrm{softmax}\big(W_t\,[\,u;\ v;\ |u - v|\,]\big), \quad W_t \in \mathbb{R}^{3n \times k} || || **classification**: cross-entropy over $k$ labels; [!NOTE] head for training only :: The softmax head over $[u; v; |u - v|]$ exists only during training. Its gradients shape $u$ and $v$; at inference it's thrown away and only the cosine is used.
L & = \big(\cos(u, v) - y\big)^2 || || **regression**: mean squared error against a gold similarity score $y$
L & = \max\big(\lVert s_a - s_p \rVert - \lVert s_a - s_n \rVert + \epsilon,\ 0\big) || || **triplet**: anchor $a$ closer to positive $p$ than to negative $n$, by margin $\epsilon = 1$ (Euclidean distance); a [hinge](../../classical-ml/04-svm.md), like DRMM's pairwise loss
```

**Training details (the default model):**

- **Data:** SNLI (570k sentence pairs) + MultiNLI (430k), labeled *entailment*, *contradiction* or *neutral*.
- **Objective:** the 3-way classification objective, for one epoch.
- **Optimizer:** Adam, learning rate 2e−5, batch size 16, linear warm-up over the first 10% of training data.
- **Pooling:** mean.

> [!INTUITION]
> **Why NLI data.** Deciding whether one sentence entails or contradicts another forces the model to encode what each sentence *means*. Earlier sentence-embedding work (InferSent) had already found NLI to be good training data for this.

---

## Takeaways

- **SBERT = BERT as a bi-encoder:** encode each text once, pool to one vector, compare with cosine.
- **Cost:** comparing $n$ texts takes $n$ BERT passes instead of $n(n-1)/2$, and the vectors can be indexed for search.
- **Raw BERT vectors are poor for cosine,** worse than averaged GloVe. Fine-tuning with a similarity objective is what makes the vectors comparable.
- **Training:** a siamese network (shared weights) on NLI data with a classification head over $[u; v; |u - v|]$, discarded at inference.

## Open questions

- SBERT is trained for symmetric sentence similarity. Search is asymmetric: a short query against a long passage. What changes when you train a bi-encoder for retrieval? ([#12 DPR](08-dpr.md))
- A bi-encoder compresses each text into one vector before it sees the other text. How much accuracy does that cost against a cross-encoder ([#10](07-bert-reranking.md))?

---

## Good questions

<details class="q">
<summary>Why is a BERT cross-encoder impractical for similarity search?</summary>

Its score needs both texts in the same input, so nothing can be computed ahead of time. Comparing n texts takes n(n−1)/2 BERT passes (about 50 million for 10,000 sentences), and every new query needs a pass against every document. A bi-encoder encodes each text once and compares vectors.

</details>

<details class="q">
<summary>Why are raw BERT outputs bad sentence embeddings?</summary>

Pretraining never asked for sentence vectors whose cosine reflects meaning. The [CLS] output was trained to feed a classifier, and the token outputs to predict masked words. Cosine weighs every dimension equally, so these vectors cluster for reasons unrelated to meaning, and fall behind even averaged GloVe vectors.

</details>

<details class="q">
<summary>What do the tied (siamese) weights buy?</summary>

Both texts are encoded by the same function, so their vectors live in the same space and a cosine between them is meaningful. The similarity is symmetric, and there's only one model to train and serve.

</details>

<details class="q">
<summary>How can a classifier head that's thrown away still produce good embeddings?</summary>

The head only sees u, v and |u − v|, so the only way to classify a pair correctly is for the encoder to put the information in those vectors. Training pushes entailing pairs to have small differences and contradicting pairs large ones. At inference that structure stays in u and v, and the cosine reads it off directly.

</details>

<details class="q">
<summary>When would you use a cross-encoder over a bi-encoder?</summary>

A cross-encoder lets every word of one text attend to every word of the other, so it catches fine-grained matches a single vector can lose (DRMM's argument against representation-based models). A bi-encoder is what makes searching a large collection feasible. So the usual design is both: retrieve candidates with a bi-encoder, then re-rank them with a cross-encoder.

</details>
