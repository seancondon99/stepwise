"""Figures for notes/information-retrieval/2-neural-ranking/08-dpr.md"""
import os
from svgplot import *

OUT = os.path.join(os.path.dirname(__file__), "../../notes/information-retrieval/2-neural-ranking/figures")

EXTRA = """
  .blk { fill: #ffffff; stroke: #1f2328; stroke-width: 1.4; }
  .net { fill: #e9effb; stroke: #2f6fdb; stroke-width: 1.4; }
  .idx { fill: #fdf3e8; stroke: #d9822b; stroke-width: 1.4; }
  .line-t { stroke: #9ca3af; stroke-width: 6; stroke-linecap: round; }
  .line-q { stroke: #2f6fdb; stroke-width: 6; stroke-linecap: round; }
  .pos { fill: #2e9e6a; } .neg { fill: #d0d4da; } .hard { fill: #d9822b; }
  .cell-text { fill: #ffffff; font-weight: 600; }
  .bar-a { fill: #9ca3af; } .bar-b { fill: #2f6fdb; } .bar-c { fill: #2e9e6a; }
  @media (prefers-color-scheme: dark) {
    .blk { fill: #1d2025; stroke: #e6e6e3; }
    .net { fill: #263450; stroke: #7aa7ff; }
    .idx { fill: #3a2a1a; stroke: #f0a35e; }
    .line-t { stroke: #6b7280; }
    .line-q { stroke: #7aa7ff; }
    .pos { fill: #5cc495; } .neg { fill: #3a3f47; } .hard { fill: #f0a35e; }
    .cell-text { fill: #16181c; }
    .bar-a { fill: #6b7280; } .bar-b { fill: #7aa7ff; } .bar-c { fill: #5cc495; }
  }
"""

MARK = ('<defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
        '<path class="ahead" d="M0,0 L10,5 L0,10 z"/></marker></defs>')


def rect(x, y, w, h, cls="blk", rx=4):
    return f'<rect class="{cls}" x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}"/>'


def arrow(x1, y1, x2, y2):
    return f'<line class="arrow" x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" marker-end="url(#ah)"/>'


# ---------------------------------------------------------------- Fig 1: inverse cloze task
def fig_ict():
    b = [MARK]
    b.append(text(20, 22, "a passage", "muted small"))
    b.append(rect(20, 32, 220, 150, "blk", 6))
    lens = [180, 160, 190, 150, 170, 120]
    for i, L in enumerate(lens):
        y = 54 + i * 22
        b.append(f'<line class="{"line-q" if i == 2 else "line-t"}" x1="36" x2="{36 + L}" y1="{y}" y2="{y}"/>')
    b.append(arrow(250, 98, 330, 64))
    b.append(arrow(250, 116, 330, 150))
    b.append(text(340, 52, "pseudo-query", "small title"))
    b.append(f'<line class="line-q" x1="340" x2="520" y1="70" y2="70"/>')
    b.append(text(340, 92, "the removed sentence", "muted small"))
    b.append(text(340, 132, "pseudo-positive passage", "small title"))
    for i, L in enumerate([160, 150, 120]):
        y = 150 + i * 14
        b.append(f'<line class="line-t" x1="340" x2="{340 + L}" y1="{y}" y2="{y}"/>')
    b.append(text(340, 208, "everything around it", "muted small"))
    return svg(620, 220, "\n".join(b), "Inverse cloze task: one sentence is removed from a passage; it becomes a pseudo-query and the rest of the passage its positive", EXTRA)


# ---------------------------------------------------------------- Fig 2: DPR at inference
def fig_arch():
    b = [MARK]
    # passages side
    b.append(text(120, 22, "offline", "muted small", "middle"))
    for k in range(3):
        b.append(rect(60 + k * 8, 250 - k * 8, 110, 60, "blk", 5))
    b.append(text(125, 278, "21M passages", "small", "middle"))
    b.append(arrow(125, 232, 125, 196))
    b.append(rect(55, 140, 140, 54, "net", 8))
    b.append(text(125, 164, "E_P(·)", "small title", "middle"))
    b.append(text(125, 182, "BERT-base", "muted small", "middle"))
    b.append(arrow(125, 138, 125, 104))
    b.append(rect(45, 50, 160, 52, "idx", 8))
    b.append(text(125, 72, "FAISS index", "small title", "middle"))
    b.append(text(125, 90, "768-d passage vectors", "muted small", "middle"))
    # query side
    b.append(text(560, 22, "at query time", "muted small", "middle"))
    b.append(rect(490, 256, 140, 40, "blk", 6))
    b.append(text(560, 281, "question q", "small", "middle"))
    b.append(arrow(560, 254, 560, 196))
    b.append(rect(490, 140, 140, 54, "net", 8))
    b.append(text(560, 164, "E_Q(·)", "small title", "middle"))
    b.append(text(560, 182, "a separate BERT-base", "muted small", "middle"))
    b.append(arrow(560, 138, 560, 104))
    b.append(rect(520, 76, 80, 26, "blk", 5))
    b.append(text(560, 94, "v_q", "small title", "middle"))
    # search
    b.append(arrow(518, 89, 209, 80))
    b.append(text(362, 72, "max inner product search", "small", "middle"))
    b.append(text(362, 104, "top-k passages by  v_q · E_P(p)", "muted small", "middle"))
    return svg(700, 310, "\n".join(b), "DPR: passages are encoded offline by E_P into a FAISS index; at query time E_Q encodes the question and the index returns the passages with the largest dot product", EXTRA)


# ---------------------------------------------------------------- Fig 3: in-batch negatives (+ BM25 hard negatives)
def fig_inbatch():
    B, cs = 4, 46
    gx, gy = 120, 60
    b = []
    b.append(text(gx + B * cs / 2, 26, "positives of the batch's questions", "muted small", "middle"))
    b.append(text(gx + B * cs + 18 + B * cs / 2, 26, "one BM25 negative per question", "muted small", "middle"))
    for c in range(B):
        b.append(text(gx + c * cs + cs / 2, 48, f"p{c + 1}⁺", "small", "middle"))
        b.append(text(gx + B * cs + 18 + c * cs + cs / 2, 48, f"h{c + 1}", "small", "middle"))
    for r in range(B):
        b.append(text(gx - 12, gy + r * cs + cs / 2 + 5, f"q{r + 1}", "small", "end"))
        for c in range(B):
            cls = "pos" if r == c else "neg"
            b.append(rect(gx + c * cs + 2, gy + r * cs + 2, cs - 4, cs - 4, cls, 4))
            if r == c:
                b.append(text(gx + c * cs + cs / 2, gy + r * cs + cs / 2 + 5, "+", "small cell-text", "middle"))
        for c in range(B):
            b.append(rect(gx + B * cs + 18 + c * cs + 2, gy + r * cs + 2, cs - 4, cs - 4, "hard", 4))
    lx = gx + 2 * B * cs + 40
    for i, (cls, lab) in enumerate([("pos", "positive (diagonal)"), ("neg", "in-batch negative: another"),
                                    (None, "question's positive (\"gold\")"), ("hard", "BM25 hard negative,"),
                                    (None, "shared by the whole batch")]):
        y = gy + 14 + i * 22
        if cls:
            b.append(rect(lx, y - 11, 14, 14, cls, 3))
        b.append(text(lx + 22, y, lab, "small"))
    b.append(text(gx + B * cs + 9, gy + B * cs + 26, "S = Q Pᵀ : one row of scores per question, softmax across the row", "muted small", "middle"))
    return svg(760, gy + B * cs + 40, "\n".join(b),
               "In-batch negatives: the similarity matrix between a batch's questions and passages has positives on the diagonal; every other question's positive is a negative, plus one shared BM25 hard negative per question", EXTRA)


# ---------------------------------------------------------------- Fig 4: Table 3 as bars (top-20 accuracy)
ROWS = [("random, 7", 64.3, "a"), ("BM25, 7", 63.3, "a"), ("gold, 7", 63.1, "a"),
        ("gold, 7", 69.1, "b"), ("gold, 31", 70.8, "b"), ("gold, 127", 73.0, "b"),
        ("gold 31 + BM25 32", 77.3, "c"), ("gold 31 + BM25 64", 76.4, "c"), ("gold 127 + BM25 128", 78.0, "c")]


def fig_table3():
    P = Plot(190, 20, 470, 9 * 26, (55, 80), (0, 9))
    b = []
    for t in [55, 60, 65, 70, 75, 80]:
        b.append(f'<line class="grid" x1="{P.X(t):.1f}" x2="{P.X(t):.1f}" y1="{P.y0}" y2="{P.y0 + P.h}"/>')
        b.append(text(P.X(t), P.y0 + P.h + 18, str(t), "muted small", "middle"))
    for i, (lab, v, g) in enumerate(ROWS):
        y = P.y0 + i * 26 + 4
        b.append(rect(P.X(55), y, P.X(v) - P.X(55), 18, f"bar-{g}", 2))
        b.append(text(P.X(v) + 6, y + 14, f"{v:.1f}", "small"))
        b.append(text(P.x0 - 8, y + 14, lab, "small", "end"))
    b.append(text(P.x0 + P.w / 2, P.y0 + P.h + 40, "top-20 retrieval accuracy (%), Natural Questions dev", "muted", "middle"))
    ly = P.y0 + P.h + 64
    for i, (g, lab) in enumerate([("a", "own negatives per question"), ("b", "in-batch negatives"), ("c", "in-batch + BM25 hard negatives")]):
        x = 40 + i * 220
        b.append(rect(x, ly - 11, 14, 14, f"bar-{g}", 3))
        b.append(text(x + 22, ly, lab, "small"))
    return svg(720, ly + 14, "\n".join(b), "Top-20 accuracy by negative-sampling scheme: about 63 to 64 without in-batch training, up to 73 with in-batch negatives, and 76 to 78 with an added BM25 hard negative", EXTRA)


if __name__ == "__main__":
    write_all(OUT, [
        ("dpr-ict.svg", fig_ict),
        ("dpr-arch.svg", fig_arch),
        ("dpr-inbatch.svg", fig_inbatch),
        ("dpr-table3.svg", fig_table3),
    ])
