"""Figures for notes/information-retrieval/2-neural-ranking/07-bert-reranking.md"""
import os
from svgplot import *

OUT = os.path.join(os.path.dirname(__file__), "../../notes/information-retrieval/2-neural-ranking/figures")

EXTRA = """
  .blk { fill: #ffffff; stroke: #1f2328; stroke-width: 1.4; }
  .net { fill: #e9effb; stroke: #2f6fdb; stroke-width: 1.4; }
  .tq { fill: #2f6fdb; } .tp { fill: #d9822b; } .ts { fill: #6b7280; }
  .tok-text { fill: #ffffff; font-weight: 600; }
  .on-q { fill: #2f6fdb; } .on-p { fill: #d9822b; } .on-x { fill: #2e9e6a; }
  .off { fill: #ececea; }
  .stage { fill: #ffffff; stroke: #9ca3af; stroke-width: 1.3; }
  .stage-hi { fill: #fdf3e8; stroke: #d9822b; stroke-width: 1.6; }
  @media (prefers-color-scheme: dark) {
    .blk { fill: #1d2025; stroke: #e6e6e3; }
    .net { fill: #263450; stroke: #7aa7ff; }
    .tq { fill: #7aa7ff; } .tp { fill: #f0a35e; } .ts { fill: #9aa0a8; }
    .tok-text { fill: #16181c; }
    .on-q { fill: #7aa7ff; } .on-p { fill: #f0a35e; } .on-x { fill: #5cc495; }
    .off { fill: #2a2e34; }
    .stage { fill: #1d2025; stroke: #6b7280; }
    .stage-hi { fill: #3a2a1a; stroke: #f0a35e; }
  }
"""

MARK = ('<defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
        '<path class="ahead" d="M0,0 L10,5 L0,10 z"/></marker></defs>')


def rect(x, y, w, h, cls="blk", rx=4):
    return f'<rect class="{cls}" x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}"/>'


def arrow(x1, y1, x2, y2):
    return f'<line class="arrow" x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" marker-end="url(#ah)"/>'


# ---------------------------------------------------------------- Fig 1: the cross-encoder re-ranker
def fig_reranker():
    toks = [("[CLS]", "ts"), ("what", "tq"), ("is", "tq"), ("bm25", "tq"), ("[SEP]", "ts"),
            ("bm25", "tp"), ("is", "tp"), ("a", "tp"), ("ranking", "tp"), ("function", "tp"), ("…", "tp"), ("[SEP]", "ts")]
    b = [MARK]
    x0, w, gap, y = 40, 52, 6, 300
    for i, (t, c) in enumerate(toks):
        x = x0 + i * (w + gap)
        b.append(rect(x, y, w, 26, c, 5))
        b.append(text(x + w / 2, y + 17, t, "small tok-text", "middle"))
    qx0, qx1 = x0 + (w + gap), x0 + 4 * (w + gap) - gap
    px0, px1 = x0 + 5 * (w + gap), x0 + 11 * (w + gap) - gap
    for a, z, lab in [(qx0, qx1, "query (sentence A): ≤ 64 tokens"), (px0, px1, "passage (sentence B)")]:
        b.append(f'<line class="axis" x1="{a}" x2="{z}" y1="{y + 36}" y2="{y + 36}"/>')
        b.append(text((a + z) / 2, y + 52, lab, "muted small", "middle"))
    b.append(text(x0 + 6 * (w + gap), y + 72, "whole input ≤ 512 tokens", "muted small", "middle"))
    # BERT stack
    bx0, bx1 = x0 - 6, x0 + 12 * (w + gap)
    b.append(rect(bx0, 150, bx1 - bx0, 110, "net", 8))
    b.append(text((bx0 + bx1) / 2, 196, "BERT-Large: 24 transformer layers", "small title", "middle"))
    b.append(text((bx0 + bx1) / 2, 216, "every token attends to every other token, query and passage alike", "muted small", "middle"))
    for i in range(len(toks)):
        cx = x0 + i * (w + gap) + w / 2
        b.append(arrow(cx, y - 2, cx, 262))
    # CLS output -> head
    cx = x0 + w / 2
    b.append(rect(cx - 24, 104, 48, 24, "ts", 5))
    b.append(text(cx, 120, "h_CLS", "small tok-text", "middle"))
    b.append(arrow(cx, 148, cx, 130))
    b.append(arrow(cx + 26, 116, 140, 116))
    b.append(rect(142, 100, 220, 32, "blk", 6))
    b.append(text(252, 121, "single layer → sigmoid", "small", "middle"))
    b.append(arrow(364, 116, 400, 116))
    b.append(text(406, 121, "s = P(passage is relevant)", "small title"))
    b.append(text(cx - 24, 88, "first output vector", "muted small"))
    return svg(760, 386, "\n".join(b),
               "Cross-encoder: CLS, query tokens, SEP, passage tokens, SEP go through BERT together; the CLS output feeds a single layer that outputs the relevance probability", EXTRA)


# ---------------------------------------------------------------- Fig 2: who can attend to whom
def fig_attention():
    b = []
    nq, np_, cs = 4, 7, 22
    for p, (title, cross) in enumerate([("cross-encoder (this paper)", True), ("bi-encoder (DSSM, Sentence-BERT, DPR)", False)]):
        gx, gy = 70 + p * 370, 56
        b.append(text(gx + (nq + np_) * cs / 2, 22, title, "small title", "middle"))
        n = nq + np_
        for r in range(n):
            for c in range(n):
                rq, cq = r < nq, c < nq
                if rq and cq:
                    cls = "on-q"
                elif not rq and not cq:
                    cls = "on-p"
                else:
                    cls = "on-x" if cross else "off"
                b.append(f'<rect class="{cls}" x="{gx + c * cs + 1}" y="{gy + r * cs + 1}" width="{cs - 2}" height="{cs - 2}" rx="2"/>')
        b.append(text(gx - 8, gy + nq * cs / 2 + 4, "query", "muted small", "end"))
        b.append(text(gx - 8, gy + (nq + np_ / 2) * cs + 4, "passage", "muted small", "end"))
        b.append(text(gx + nq * cs / 2, gy + n * cs + 18, "query", "muted small", "middle"))
        b.append(text(gx + (nq + np_ / 2) * cs, gy + n * cs + 18, "passage", "muted small", "middle"))
        b.append(text(gx + n * cs / 2, gy + n * cs + 40,
                      "green: query ↔ passage attention" if cross else "query and passage never see each other", "small", "middle"))
    return svg(760, 360, "\n".join(b),
               "Attention patterns: in a cross-encoder query and passage tokens attend to each other in every layer; in a bi-encoder the two blocks are separate", EXTRA)


# ---------------------------------------------------------------- Fig 3: the pipeline
def fig_pipeline():
    b = [MARK]
    stages = [("corpus", "millions of passages", "stage"), ("BM25", "top 1,000", "stage"),
              ("BERT re-ranker", "score each of the 1,000", "stage-hi"), ("answer generation", "top 10–50", "stage")]
    x, w, gap = 10, 160, 30
    for i, (t, sub, cls) in enumerate(stages):
        xx = x + i * (w + gap)
        b.append(rect(xx, 20, w, 56, cls, 8))
        b.append(text(xx + w / 2, 44, t, "small title", "middle"))
        b.append(text(xx + w / 2, 62, sub, "muted small", "middle"))
        if i:
            b.append(arrow(xx - gap + 2, 48, xx - 3, 48))
    b.append(text(x + 2 * (w + gap) + w / 2, 96, "this paper", "small", "middle"))
    return svg(760, 106, "\n".join(b), "Pipeline: BM25 retrieves 1,000 passages, the BERT re-ranker scores them, the top ones go to answer generation", EXTRA)


if __name__ == "__main__":
    write_all(OUT, [
        ("bert-reranker.svg", fig_reranker),
        ("bert-attention.svg", fig_attention),
        ("bert-pipeline.svg", fig_pipeline),
    ])
