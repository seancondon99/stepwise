# Passage Re-ranking with BERT

**Nogueira & Cho — Passage Re-ranking with BERT** · *2019*

> **Why read it:** BERT as a cross-encoder re-ranker.

**Companion reading:**

- Nogueira et al. — Document Ranking with a Pretrained Sequence-to-Sequence Model (monoT5, 2020)

---

## Two advances that made it possible

1. **MS MARCO:** about 1M queries from real Bing users, each with relevant passages annotated by humans. Before it, there were few large passage-ranking datasets, which had held back neural rankers like DRMM ([#9](06a-drmm.md)).
2. **BERT:** a general-purpose, pretrained natural language model.

---

## What is BERT?

BERT (Devlin et al., 2018) is a stack of **transformer encoder** layers, pretrained on a lot of unlabeled text and then fine-tuned for a task.

```derivation
h^{(0)}_t & = e^{\text{token}}_t + e^{\text{pos}}_t + e^{\text{seg}}_t || || [!NOTE] input :: Text is split into WordPiece tokens (~30k vocabulary). The segment embedding says whether a token belongs to sentence A or sentence B, which is how BERT takes a *pair* of texts.
\mathrm{Attn}(Q, K, V) & = \mathrm{softmax}\Big( \frac{Q K^\top}{\sqrt{d}} \Big)\, V || || [!INTUITION] self-attention :: Each token's new vector is a weighted mix of **every** token's vector in the input. The weights come from how well its query $Q$ matches each token's key $K$. So every layer lets every token look at every other token.
h^{(l)} & = \mathrm{Layer}\big(h^{(l-1)}\big), \quad l = 1, \dots, L || || attention + feed-forward. Base: 12 layers, 110M params. **Large: 24 layers**, 340M params
```

**Pretraining** (BooksCorpus + English Wikipedia), two tasks at once:

- **Masked language modeling:** hide 15% of the tokens and predict them. Unlike a left-to-right language model, BERT uses the words on **both** sides of a gap.
- **Next sentence prediction:** given sentences A and B, predict from the `[CLS]` output whether B really follows A. This is why BERT takes the form `[CLS] A [SEP] B [SEP]`, and why `[CLS]` is trained to summarize the *relationship* between two texts.

**Fine-tuning:** put a small layer on top and keep training **all** the weights on the new task. The re-ranker is exactly this: the pretraining question "does B follow A?" becomes "is passage B relevant to query A?".

> [!INTUITION]
> **Why this makes a strong ranker.** The query and the passage go through BERT as **one input**, so in every one of the 24 layers each query token can attend to each passage token. That's the interaction-based idea from DRMM ([#9](06a-drmm.md)) taken to its limit: DRMM compares fixed word2vec vectors once, with one cosine per term pair, while BERT learns contextual interactions at every layer. Models built this way are called **cross-encoders**.

<figure>
  <img src="figures/bert-attention.svg" alt="Attention patterns: cross-encoder query and passage attend to each other; bi-encoder blocks are separate">
  <figcaption>Which tokens can attend to which. In a cross-encoder, query and passage interact in every layer (green). A bi-encoder encodes each text separately, so they only meet in a final dot product or cosine.</figcaption>
</figure>

---

## BERT re-ranker

<figure>
  <img src="figures/bert-pipeline.svg" alt="Pipeline: BM25 retrieves 1,000 passages, the BERT re-ranker scores them, the top ones go to answer generation">
  <figcaption>The re-ranker is the second stage: it only ever scores BM25's top 1,000 candidates.</figcaption>
</figure>

<figure>
  <img src="figures/bert-reranker.svg" alt="Cross-encoder: CLS, query, SEP, passage, SEP go through BERT-Large; the CLS output feeds a single layer that outputs the relevance probability">
  <figcaption>Query as sentence A, passage as sentence B, one pass through BERT-Large, one probability out.</figcaption>
</figure>

```derivation
\text{input} & = \texttt{[CLS]}\ \text{query}\ \texttt{[SEP]}\ \text{passage}\ \texttt{[SEP]} || || query truncated to 64 tokens; whole input to 512
s_j & = \sigma\big(w^\top h_{\texttt{[CLS]}} + b\big) || || single-layer head with one output neuron: probability passage $j$ is relevant
L & = -\sum_{j \in J_{\text{pos}}} \log s_j \;-\; \sum_{j \in J_{\text{neg}}} \log (1 - s_j) || 1 || [!NOTE] cross-entropy :: Binary cross-entropy, the same loss as [logistic regression](../../classical-ml/03-logistic-regression.md). $J_{\text{pos}}$: relevant passages. $J_{\text{neg}}$: non-relevant passages from BM25's top 1,000.
```

- Each passage is scored **independently**, and the final list is the 1,000 candidates sorted by $s_j$.
- Training starts from pretrained BERT-Large and fine-tunes every weight.

---

## Takeaways

- **Two ingredients:** a large labeled passage-ranking dataset (MS MARCO) and a pretrained language model (BERT).
- **The whole method:** feed `[CLS] query [SEP] passage [SEP]` to BERT, put one layer on the `[CLS]` output, and train with binary cross-entropy against BM25 negatives.
- **Cross-encoder:** query and passage attend to each other in every layer. That's very accurate, and it costs one full BERT pass per (query, passage) pair, so it re-ranks a short candidate list.

## Open questions

- The loss treats each passage on its own. Would a pairwise or listwise loss ([#2](../1-foundations/02-lambdamart.md)) rank better?
- Scoring 1,000 passages means 1,000 BERT-Large passes per query. How do you get most of the quality for less compute? (ColBERT, [#13](09-colbert.md))

---

## Good questions

<details class="q">
<summary>Why can a cross-encoder only re-rank, and not retrieve from the whole corpus?</summary>

Its score depends on the query and the passage together, so nothing can be computed ahead of time: every (query, passage) pair needs its own full BERT pass at query time. That's affordable for 1,000 candidates and impossible for millions of passages. A bi-encoder encodes passages once, offline, and only has to encode the query at search time.

</details>

<details class="q">
<summary>What does the [CLS] vector represent, and why use it for the score?</summary>

It's the output at the first position. In pretraining, next-sentence prediction is read off it, so it learns to summarize how sentence A relates to sentence B. Fine-tuning repurposes that summary for "is B relevant to A?".

</details>

<details class="q">
<summary>Is this re-ranker pointwise, pairwise or listwise?</summary>

Pointwise: the loss is binary cross-entropy on each (query, passage) pair with its own label, and passages are scored independently. The query-passage interaction happens inside the model, and has nothing to do with how the loss is set up.

</details>

<details class="q">
<summary>Why take negatives from BM25's top 1,000?</summary>

Those are exactly the candidates the re-ranker will see at test time, so training matches how it's used. They're also hard negatives: they share words with the query, so the model has to learn more than "do the words overlap?".

</details>

<details class="q">
<summary>How does this relate to DRMM?</summary>

Both are interaction-based: they compare query and document terms directly instead of comparing two summary vectors. DRMM uses fixed word2vec vectors, one cosine per term pair, and a hand-designed histogram. BERT learns the interactions itself, with contextual token vectors, in every layer.

</details>

<details class="q">
<summary>Why cap the query at 64 tokens and the input at 512?</summary>

BERT has position embeddings for 512 positions, and attention cost grows with the square of the input length. Queries are short, so 64 tokens loses almost nothing and leaves the rest for the passage. Longer documents have to be split into passages.

</details>
