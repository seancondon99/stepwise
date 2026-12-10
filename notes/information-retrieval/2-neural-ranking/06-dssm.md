# DSSM

**Huang et al. — Learning Deep Structured Semantic Models for Web Search using Clickthrough Data** · *CIKM 2013*

> **Why read it:** The first two-tower model trained on clicks.

---

## From LSA to DSSM

Every model below compares a query and a document as two vectors. Each step changes how those vectors are learned:

| step | how query and doc are compared | what it fixed | what was still missing |
|---|---|---|---|
| **keyword matching** (TF-IDF, BM25) | shared words | | different words for the same concept never match |
| **LSA** | cosine in an SVD "concept space" | vocabulary mismatch | trained to explain word co-occurrence, with no notion of relevance |
| **deep autoencoder** | cosine of a learned bottleneck | nonlinear concepts | trained to reconstruct text; vocabulary cut to ~2k words |
| **DSSM** | cosine of two neural encoders | trained on clicks to rank; 500k-word vocabulary via word hashing | |

---

## The problem

- In the early 2010s, most web search matched **keywords** between the query and the document. A concept written with different words ("auto loan" vs. "car financing") doesn't match.
- **Latent Semantic Analysis (LSA)** partially got around this by matching in a lower-dimensional "concept space".

> [!NOTE]
> **What LSA is.** It's a low-rank factorization (SVD) of the term-document matrix. The effect is close to a soft clustering: terms that occur in similar documents get grouped into the same concept directions.

---

## Latent Semantic Analysis (LSA)

```derivation
A & \in \mathbb{R}^{|V| \times N}, \quad A_{td} = \text{count of term } t \text{ in doc } d || || term-document matrix
A & = U\, \Sigma\, V^\top || || SVD
A & \approx U_k\, \Sigma_k\, V_k^\top || || keep the top $k$ concepts, ordered by $\Sigma$
\hat q & = U_k^\top q, \quad \hat d = U_k^\top d || || [!NOTE] projection :: Terms and documents land in the same $k$-dimensional space. Using $U_k^\top$ for both is one common choice. The paper writes $\hat D = \mathbf{A}^\top D$, where its $\mathbf{A}$ is the projection matrix (a different $A$ from ours).
\mathrm{sim}(q, d) & = \frac{\hat q^\top \hat d}{\lVert \hat q \rVert\, \lVert \hat d \rVert} || 1 || cosine similarity in concept space
```

<figure>
  <img src="figures/dssm-svd.svg" alt="SVD of the term-document matrix into U, Sigma and V transpose, keeping the top k concepts">
  <figcaption>U: how strongly each term loads on each concept. Σ: how important each concept is. Vᵀ: how strongly each document loads on each concept.</figcaption>
</figure>

### What is "concept space"? Notes from linear algebra

```derivation
AA^\top & \in \mathbb{R}^{|V| \times |V|}, \quad (AA^\top)_{ij} = \sum_d A_{id} A_{jd} || || **term-term co-occurrence**: with 0/1 entries, the number of docs where $t_i$ and $t_j$ occur together
A^\top A & \in \mathbb{R}^{N \times N} || || **doc-doc**: with 0/1 entries, the number of terms $d_i$ and $d_j$ share
AA^\top u_i & = \sigma_i^2\, u_i, \qquad A^\top A\, v_i = \sigma_i^2\, v_i || || columns of $U$ / $V$ = eigenvectors of $AA^\top$ / $A^\top A$
\Sigma & = \mathrm{diag}(\sigma_1, \sigma_2, \dots) || || [!NOTE] singular values :: $\Sigma$ holds the **singular values** $\sigma_i$, the square roots of the eigenvalues of $AA^\top$. $A^\top A$ has the same nonzero eigenvalues.
```

Each axis of $AA^\top$ is a word, so a vector $u$ is a mix of words, e.g. $u = 0.8\,\textsf{car} + 0.3\,\textsf{oil} + 0.1\,\textsf{automobile}$.

```derivation
A^\top u & \in \mathbb{R}^N || || score each doc by how much of $u$'s vocabulary it contains
AA^\top u & = \sum_d (d^\top u)\, d || || [!INTUITION] co-occurrence :: Add up all the documents, each weighted by how similar it is to $u$. The result is a word vector. Put in "car" and you get back "car", plus some "automobile", "gas" and so on. It's literally just term co-occurrence.
AA^\top v & = \lambda\, v || || [!INTUITION] concept :: An eigenvector is a mix of words that $AA^\top$ doesn't pull in a different direction; it only scales it. That self-consistent pattern of co-occurring words is what we call an abstract concept.
```

<figure>
  <img src="figures/dssm-cooccur.svg" alt="Toy corpus: AA-transpose times the car vector, and the top two eigenvectors">
  <figcaption>Toy corpus of 7 docs about cars or fruit. AAᵀ·"car" returns car plus automobile, gas and oil. The top two eigenvectors of AAᵀ are a fruit concept and a car concept.</figcaption>
</figure>

---

## Issues with other architectures

The paper walks through about a dozen earlier ranking models. Each falls short for one of two reasons:

> [!PROBLEM]
> 1. **Wrong objective.** The model is trained on an objective that doesn't map well to IR metrics like NDCG.
> 2. **Doesn't scale.** Training means multiplying huge matrices that grow with vocabulary size.

> [!NOTE]
> In practice people work around #2 by trimming the vocabulary, which hurts performance.

### Direct precursor: autoencoders

DSSM is a direct improvement on deep autoencoders for IR (Salakhutdinov & Hinton's semantic hashing):

```derivation
x & \;\to\; h = \mathrm{enc}(x) \;\to\; \hat x = \mathrm{dec}(h) || || doc term vector → latent representation → reconstructed term vector
L & = \mathrm{CE}(x, \hat x) || || [!PROBLEM] reconstruction loss :: Rebuilding the document's term vector is a poor training signal for ranking documents against a query.
x & \in \mathbb{R}^{\sim 2000} || || [!PROBLEM] small vocabulary :: For compute, term vectors use only the ~2,000 most frequent words.
```

---

## DSSMs

DSSM fixes both autoencoder problems:

1. Queries and documents are projected into a **shared latent space** by learned encoders, trained **jointly** on clicks.
2. Input term vectors are **hashed**, which condenses sparse 500k-word vectors into ~30k-dimensional ones.

<figure>
  <img src="figures/dssm-arch.svg" alt="DSSM architecture: query and documents pass through word hashing and tanh layers to 128-d vectors, scored by cosine and trained with a softmax">
  <figcaption>Each text goes 500k → 30k (fixed word hashing) → 300 → 300 → 128. Training scores the clicked doc and 4 random docs by cosine and applies a softmax.</figcaption>
</figure>

```derivation
l_1 & = W_1\, x || || word hashing: a fixed matrix, never trained
l_i & = \tanh(W_i\, l_{i-1} + b_i), \quad i = 2, \dots, N - 1 || || two hidden layers of 300
y & = \tanh(W_N\, l_{N-1} + b_N) || || 128-d concept vector
R(Q, D) & = \cos(y_Q, y_D) || || relevance = cosine in the shared space
P(D^+ \mid Q) & = \frac{\exp(\gamma R(Q, D^+))}{\sum_{D' \in \mathbf{D}} \exp(\gamma R(Q, D'))} || || [!INTUITION] relative objective :: Each batch has one clicked (relevant) doc and a few random ones. The model only has to put the clicked doc above the sampled ones, a ranking objective on clicks. The paper found no significant difference between ways of sampling the random docs.
L(\Lambda) & = -\log \prod_{(Q, D^+)} P(D^+ \mid Q) || || maximize the likelihood of the clicked docs; mini-batch SGD
```

### Word hashing

1. Take a word and add start/end markers: "good" → "#good#".
2. Break it into letter $n$-grams (trigrams): "#good#" → [#go, goo, ood, od#].
3. Represent the word as a vector over **all letter trigrams**: a deterministic projection of the vocabulary into a much lower-dimensional space.

<figure>
  <img src="figures/dssm-hashing.svg" alt="Word hashing: good and goods break into letter trigrams and share three of them">
  <figcaption>There are collisions (two words with the same trigram vector), but the rate is very small. Variants of a word share most trigrams, and unseen words still get a representation.</figcaption>
</figure>

---

## Takeaways

- **LSA** is an SVD of the term-document matrix. Its "concepts" are eigenvectors of the term co-occurrence matrix $AA^\top$.
- **Earlier semantic models** failed on the objective (trained for something other than ranking) or on scale (vocabulary trimmed to fit).
- **DSSM** fixes both: encoders trained on clicks with a softmax ranking objective, and letter-trigram hashing so a 500k-word vocabulary fits.
- **Two towers:** query and document are encoded separately and compared by cosine.

## Open questions

- Each text is a bag of letter trigrams, so word order is lost. How much does modeling order help?
- The negatives are random docs. How much would harder negatives help? ([#8 DPR](08-dpr.md))

---

## Good questions

<details class="q">
<summary>What is LSA actually computing?</summary>

The best rank-k approximation of the term-document matrix (that's what truncated SVD gives you). Each of the k directions is a group of terms that tend to appear in the same documents, so a query and a document can be close in that space without sharing a word.

</details>

<details class="q">
<summary>Why does an eigenvector of AAᵀ count as a "concept"?</summary>

Multiplying by AAᵀ spreads a word mix out to the words it co-occurs with. An eigenvector is a mix that comes back as itself, only scaled: a pattern of words that consistently show up together. The biggest eigenvalues belong to the patterns that explain the most co-occurrence.

</details>

<details class="q">
<summary>Why do LSA and autoencoders struggle as rankers?</summary>

Their training objectives are about reconstructing text (co-occurrence for LSA, the term vector for autoencoders). Nothing in training asks them to put a relevant document above an irrelevant one for a given query. DSSM trains on exactly that, using clicks.

</details>

<details class="q">
<summary>Why letter trigrams instead of words?</summary>

The number of possible words keeps growing, but the number of letter trigrams is small and fixed (~30k for English). That shrinks the input layer enough to keep a 500k-word vocabulary, maps spelling variants close together, and gives new or misspelled words a representation.

</details>

<details class="q">
<summary>Why does the two-tower design matter for serving?</summary>

A document's vector doesn't depend on the query, so every document can be encoded once, offline. At query time you encode only the query and compare it by cosine, which is cheap enough to score many candidates.

</details>
