# Dense Passage Retrieval (DPR)

**Karpukhin et al. — Dense Passage Retrieval for Open-Domain Question Answering** · *EMNLP 2020*

> **Why read it:** Negatives make dense retrieval beat BM25.

**Companion reading:**

- Xiong et al. — ANCE (ICLR 2021)
- Qu et al. — RocketQA (NAACL 2021)

---

## Big idea

**Dense representations alone can outperform BM25, if the negative examples are chosen carefully.**

- Until now this mostly hadn't worked: dense encoders were thought to need huge training sets of (question, passage) pairs, which are hard to label.
- Unsupervised pretraining objectives like the **inverse cloze task** partly got around that.

### Inverse cloze task (ICT)

<figure>
  <img src="figures/dpr-ict.svg" alt="Inverse cloze task: one sentence is removed from a passage; it becomes a pseudo-query and the rest of the passage its positive">
  <figcaption>Take a text span and mask one sentence. The masked sentence is the query; the surrounding text is the answer. That gives unlimited (pseudo-query, passage) pairs from raw text.</figcaption>
</figure>

> [!NOTE]
> **Where DPR stands on ICT.** ICT was ORQA's pretraining step (Lee et al., 2019), the first dense retriever to beat BM25 for open-domain QA. DPR argues you don't need it: ICT is expensive, a random sentence is an imperfect stand-in for a real question, and ORQA never fine-tuned its passage encoder on real question–passage pairs. DPR skips extra pretraining and just fine-tunes BERT on question–passage pairs, with a better choice of negatives.

---

## Dense Passage Retrieval

<figure>
  <img src="figures/dpr-arch.svg" alt="DPR: passages are encoded offline into a FAISS index; at query time the question encoder produces a vector and the index returns the passages with the largest dot product">
  <figcaption>Passages are encoded once, offline, and indexed. At query time only the question goes through BERT.</figcaption>
</figure>

```derivation
\mathrm{sim}(q, p) & = E_Q(q)^\top E_P(p) || 1 || [!INTUITION] decomposable :: The score is a dot product of two vectors computed separately, so every passage vector can be computed ahead of time and indexed. A cross-encoder ([#10](07-bert-reranking.md)) scores more richly but can't be precomputed.
E_Q,\ E_P & = \text{BERT-base}_{\texttt{[CLS]}} \in \mathbb{R}^{768} || || [!NOTE] separate encoders :: Two independent BERT-base networks; the `[CLS]` output is the 768-d vector. The passage encoder $E_P$ and query encoder $E_Q$ are **not** necessarily the same network. SBERT ([#11](07a-sentence-bert.md)) ties the two towers' weights because both inputs are sentences; DPR's inputs are different kinds of text (short questions, 100-word passages).
\text{top-}k(q) & = \arg\max_p\ v_q^\top E_P(p) || || $v_q = E_Q(q)$; maximum inner product search over all passage vectors (FAISS)
```

---

## Training

Pretty standard contrastive learning. An example is one question $q_i$, one positive passage $p_i^+$, and some negatives $p_{i,1}^-, \dots, p_{i,n}^-$:

```derivation
L\big(q_i, p_i^+, p_{i,1..n}^-\big) & = -\log \frac{e^{\mathrm{sim}(q_i, p_i^+)}}{e^{\mathrm{sim}(q_i, p_i^+)} + \sum_{j=1}^{n} e^{\mathrm{sim}(q_i, p_{i,j}^-)}} || 2 || [!INTUITION] same recipe as DSSM :: A softmax over one positive and $n$ negatives, as in DSSM ([#8](06-dssm.md)). What DPR changes is the encoder (BERT) and, above all, *which* negatives go in the denominator.
```

### Negative sampling

The paper tests three kinds of negatives:

1. **Random:** any random passage from the corpus.
2. **BM25:** top BM25 passages that match most question tokens but **don't contain the answer**.
3. **Gold:** positive passages paired with *other* questions in the training set.

> [!NOTE]
> **What a "gold" negative is.** Every training question comes with its own relevant (gold) passage. For question $q_i$, the gold passage of some other question $q_j$ serves as a negative: it's a real, well-formed passage that answers *a* question, just not $q_i$. Taking them **from the same mini-batch** costs nothing extra, because those passages are already encoded for their own questions.

### In-batch negatives

<figure>
  <img src="figures/dpr-inbatch.svg" alt="In-batch negatives: positives on the diagonal of the question-passage similarity matrix; other questions' positives and shared BM25 passages are negatives">
  <figcaption>A batch of B questions and their B positives gives a B × B score matrix: diagonal = positives, everything else = negatives. The best model also adds one BM25 hard negative per question, shared by the whole batch.</figcaption>
</figure>

```derivation
S & = Q P^\top \in \mathbb{R}^{B \times B} || || $Q, P$: the batch's question and passage embeddings, one row each
L & = -\frac{1}{B} \sum_{i=1}^{B} \log \frac{e^{S_{ii}}}{\sum_{j} e^{S_{ij}}} || || [!INTUITION] B² pairs for the price of B :: Each question gets $B - 1$ negatives without encoding a single extra passage. Bigger batches give more negatives for free.
```

---

## Which negatives work best?

Top-$k$ accuracy: the share of questions whose top $k$ retrieved passages contain the answer (Natural Questions dev set; paper's Table 3).

| negatives | # negatives | in-batch | top-5 | top-20 | top-100 |
|---|:-:|:-:|:-:|:-:|:-:|
| random | 7 | | 47.0 | 64.3 | 77.8 |
| BM25 | 7 | | 50.0 | 63.3 | 74.8 |
| gold | 7 | | 42.6 | 63.1 | 78.3 |
| gold | 7 | ✓ | 51.1 | 69.1 | 80.8 |
| gold | 31 | ✓ | 52.1 | 70.8 | 82.1 |
| gold | 127 | ✓ | 55.8 | 73.0 | 83.1 |
| gold + 1 BM25 per question | 31 + 32 | ✓ | 65.0 | 77.3 | 84.4 |
| gold + 2 BM25 per question | 31 + 64 | ✓ | 64.5 | 76.4 | 84.0 |
| **gold + 1 BM25 per question** | **127 + 128** | ✓ | **65.8** | **78.0** | **84.9** |

<figure>
  <img src="figures/dpr-table3.svg" alt="Top-20 accuracy by negative-sampling scheme">
  <figcaption>The same table's top-20 column. In-batch negatives are the first jump, one BM25 hard negative the second.</figcaption>
</figure>

- **Without in-batch training, the type of negative barely matters** (63–64% top-20 for random, BM25 and gold).
- **In-batch negatives help a lot:** the same 7 gold negatives go from 63.1 to 69.1 top-20 once they come from the batch, and accuracy keeps rising with batch size (73.0 at 127 negatives).
- **One BM25 hard negative per question is the second big jump** (73.0 → 78.0 top-20, 55.8 → 65.8 top-5). A second one doesn't help further.
- **Final model:** batch size 128, in-batch negatives plus one BM25 negative per question.

---

## Takeaways

- **Dense retrieval can beat BM25** with nothing but BERT fine-tuned on question–passage pairs, no extra pretraining.
- **Architecture:** two separate BERT encoders, `[CLS]` vectors, dot product. The score decomposes, so passages are indexed offline and searched with maximum inner product search.
- **Training:** a softmax over one positive and many negatives, the same form as DSSM.
- **Negatives are the lever:** in-batch negatives (other questions' positives, for free) plus one BM25 hard negative per question.

## Open questions

- BM25 hard negatives come from a different retriever. Would negatives mined by the dense model itself, the passages it currently ranks too high, work better? (ANCE, companion reading)
- Some "hard negatives" are probably relevant passages that just aren't labeled. How much do those false negatives hurt? (RocketQA, companion reading)

---

## Good questions

<details class="q">
<summary>Why do in-batch negatives help so much?</summary>

They multiply the number of negatives without extra encoding: a batch of 128 gives each question 127 negatives from passages already computed for other questions. They're also realistic: real, relevant-looking passages instead of random noise. Accuracy keeps climbing with batch size.

</details>

<details class="q">
<summary>Why are BM25 negatives "hard", and why does one help but two not?</summary>

They share many words with the question but don't contain the answer, so the model can't separate them by word overlap; it has to learn what actually answers the question. In-batch negatives are mostly easy, so one hard negative adds a lot. More of them don't help further, possibly because some BM25 "negatives" are actually relevant and unlabeled.

</details>

<details class="q">
<summary>Why does the similarity have to be a dot product (or another decomposable function)?</summary>

So the passage side can be computed without the question. Then all 21 million passage vectors are computed once and indexed, and a query costs one BERT pass plus a fast nearest-neighbor search. Any score that needs the question and passage together, like a cross-encoder, would need a BERT pass per passage per query.

</details>

<details class="q">
<summary>Why two separate encoders instead of one shared one?</summary>

Questions and passages are different kinds of text: short and interrogative versus 100 words of encyclopedia prose. Separate encoders can specialize for each side. SBERT shares weights because both of its inputs are sentences of the same kind.

</details>

<details class="q">
<summary>How is DPR different from DSSM?</summary>

The recipe is the same: two towers, a vector similarity, and a softmax over a positive and negatives. DPR swaps the MLP over hashed letter trigrams for pretrained BERT, uses separate towers, takes negatives from the batch plus BM25 instead of at random, and serves with an approximate nearest-neighbor index.

</details>
