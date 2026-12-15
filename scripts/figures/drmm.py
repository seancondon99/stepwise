"""Figures for notes/information-retrieval/2-neural-ranking/06a-drmm.md"""
import os
from svgplot import *

OUT = os.path.join(os.path.dirname(__file__), "../../notes/information-retrieval/2-neural-ranking/figures")

EXTRA = """
  .blk { fill: #ffffff; stroke: #1f2328; stroke-width: 1.4; }
  .net { fill: #e9effb; stroke: #2f6fdb; stroke-width: 1.4; }
  .gate { fill: #fdf3e8; stroke: #d9822b; stroke-width: 1.4; }
  .cell { stroke: #ffffff; stroke-width: 1.5; }
  .b0 { fill: #9ca3af; } .b1 { fill: #b0398f; } .b2 { fill: #d9822b; } .b3 { fill: #2e9e6a; } .b4 { fill: #2f6fdb; }
  .chip-text { fill: #ffffff; font-weight: 600; }
  .link { stroke: #9ca3af; stroke-width: 1; fill: none; }
  @media (prefers-color-scheme: dark) {
    .blk { fill: #1d2025; stroke: #e6e6e3; }
    .net { fill: #263450; stroke: #7aa7ff; }
    .gate { fill: #3a2a1a; stroke: #f0a35e; }
    .cell { stroke: #16181c; }
    .b0 { fill: #6b7280; } .b1 { fill: #e07cc4; } .b2 { fill: #f0a35e; } .b3 { fill: #5cc495; } .b4 { fill: #7aa7ff; }
    .chip-text { fill: #16181c; }
    .link { stroke: #6b7280; }
  }
"""

MARK = ('<defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
        '<path class="ahead" d="M0,0 L10,5 L0,10 z"/></marker></defs>')


def rect(x, y, w, h, cls="blk", rx=4, extra=""):
    return f'<rect class="{cls}" x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}"{extra}/>'


def arrow(x1, y1, x2, y2):
    return f'<line class="arrow" x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" marker-end="url(#ah)"/>'


# ---------------------------------------------------------------- Fig 1: representation vs interaction
def fig_two_approaches():
    b = [MARK]
    # left: representation-focused
    b.append(text(170, 20, "representation-focused", "title", "middle"))
    b.append(text(170, 38, "complex φ, simple F", "muted small", "middle"))
    for cx, lab in [(95, "T₁"), (245, "T₂")]:
        b.append(rect(cx - 45, 250, 90, 26))
        b.append(text(cx, 268, lab, "small", "middle"))
        b.append(arrow(cx, 248, cx, 222))
        b.append(f'<polygon class="net" points="{cx - 45},220 {cx + 45},220 {cx + 22},140 {cx - 22},140"/>')
        b.append(text(cx, 190, "deep net φ", "small", "middle"))
        b.append(rect(cx - 18, 108, 36, 22, "blk"))
        b.append(text(cx, 123, "vec", "muted small", "middle"))
        b.append(f'<line class="arrow" x1="{cx}" y1="106" x2="{170 + (-12 if cx < 170 else 12)}" y2="76"/>')
    b.append(f'<circle class="node" cx="170" cy="66" r="15"/>')
    b.append(text(170, 70, "F", "small", "middle"))
    b.append(text(194, 70, "cosine / MLP", "muted small"))
    b.append(text(170, 300, "DSSM, ARC-I", "muted small", "middle"))
    # right: interaction-focused
    ox = 420
    b.append(text(ox + 150, 20, "interaction-focused", "title", "middle"))
    b.append(text(ox + 150, 38, "simple φ, complex F", "muted small", "middle"))
    gx, gy, cs = ox + 60, 160, 22
    vals = [[.9, .2, .1, .3, .7, .1], [.1, .8, .2, .1, .2, .6], [.3, .1, 1, .2, .1, .2], [.2, .1, .3, .9, .1, .3]]
    for r, row in enumerate(vals):
        for c, v in enumerate(row):
            b.append(rect(gx + c * cs, gy + r * cs, cs, cs, "cell b4", 2, f' fill-opacity="{0.12 + 0.85 * v:.2f}"'))
    b.append(text(gx - 8, gy + 2 * cs + 4, "T₁", "small", "end"))
    b.append(text(gx + 3 * cs, gy + 4 * cs + 18, "T₂", "small", "middle"))
    b.append(text(gx + 3 * cs, gy + 4 * cs + 36, "local interactions (term × term)", "muted small", "middle"))
    b.append(arrow(gx + 3 * cs, gy - 4, gx + 3 * cs, 128))
    b.append(f'<polygon class="net" points="{gx},126 {gx + 6 * cs},126 {gx + 4 * cs},64 {gx + 2 * cs},64"/>')
    b.append(text(gx + 3 * cs, 104, "deep net F", "small", "middle"))
    b.append(arrow(gx + 3 * cs, 62, gx + 3 * cs, 50))
    b.append(text(gx + 3 * cs + 10, 58, "score", "muted small"))
    b.append(text(ox + 150, 300, "ARC-II, MatchPyramid, DRMM", "muted small", "middle"))
    return svg(760, 312, "\n".join(b), "Representation-focused models encode each text with a deep network then compare; interaction-focused models compare terms first and learn from the interaction matrix", EXTRA)


# ---------------------------------------------------------------- Fig 2: local interactions -> matching histogram (paper's "car" example)
BINS = [("[−1, −0.5)", -1, -0.5), ("[−0.5, 0)", -0.5, 0), ("[0, 0.5)", 0, 0.5), ("[0.5, 1)", 0.5, 1), ("exact (= 1)", 1, 1)]


def bin_of(v):
    if v >= 1:
        return 4
    for k, (_, lo, hi) in enumerate(BINS[:4]):
        if lo <= v < hi:
            return k


def fig_histogram():
    doc = [("car", 1.0), ("rent", 0.2), ("truck", 0.7), ("bump", 0.3), ("injunction", -0.1), ("runway", 0.1)]
    b = [MARK]
    # query term
    b.append(text(20, 26, "query term", "muted small"))
    b.append(rect(20, 34, 70, 30, "b4", 6))
    b.append(text(55, 54, "car", "small chip-text", "middle"))
    # doc terms + cosines
    b.append(text(140, 26, "document terms, and cos(query term, doc term)", "muted small"))
    x0, w, gap = 140, 82, 12
    for j, (t, v) in enumerate(doc):
        x = x0 + j * (w + gap)
        k = bin_of(v)
        b.append(rect(x, 34, w, 30, "blk", 6))
        b.append(text(x + w / 2, 54, t, "small", "middle"))
        b.append(rect(x + w / 2 - 22, 72, 44, 22, f"b{k}", 5))
        b.append(text(x + w / 2, 88, f"{v:g}", "small chip-text", "middle"))
    # bins + bars
    counts = [0] * 5
    for _, v in doc:
        counts[bin_of(v)] += 1
    print("histogram", counts)
    bx0, bw, bgap, base, unit = 180, 70, 36, 300, 40
    for k, (lab, _, _) in enumerate(BINS):
        x = bx0 + k * (bw + bgap)
        if counts[k]:
            b.append(rect(x, base - unit * counts[k], bw, unit * counts[k], f"b{k}", 3))
        b.append(text(x + bw / 2, base - unit * counts[k] - 8, str(counts[k]), "title", "middle"))
        b.append(text(x + bw / 2, base + 18, lab, "muted small", "middle"))
    b.append(f'<line class="axis" x1="{bx0 - 10}" x2="{bx0 + 5 * (bw + bgap) - bgap + 10}" y1="{base}" y2="{base}"/>')
    b.append(text(140, 118, "each cosine falls into a bin (color = bin); count per bin ↓", "muted small"))
    b.append(text(20, base - 40, "matching", "muted small"))
    b.append(text(20, base - 24, "histogram", "muted small"))
    b.append(text(20, base - 4, "[0, 1, 3, 1, 1]", "small title"))
    return svg(720, 330, "\n".join(b), "For query term car, cosine with each document term is counted into five strength bins, giving the histogram 0, 1, 3, 1, 1", EXTRA)


# ---------------------------------------------------------------- Fig 3: full DRMM for a two-term query
def mini_hist(x, y, counts, h=44, w=11):
    out = []
    mx = max(counts)
    for k, c in enumerate(counts):
        hh = h * c / mx
        out.append(rect(x + k * (w + 3), y + h - hh, w, hh, f"b{k}", 1.5))
    out.append(f'<line class="axis" x1="{x - 3}" x2="{x + 5 * (w + 3)}" y1="{y + h}" y2="{y + h}"/>')
    return out


def fig_drmm():
    b = [MARK]
    terms = [("bitcoin", 170, [0, 1, 4, 2, 3], "g₁ (high IDF)"), ("news", 410, [0, 2, 5, 2, 1], "g₂ (low IDF)")]
    # document strip
    b.append(rect(100, 372, 400, 26, "blk", 6))
    b.append(text(300, 390, "document terms", "muted small", "middle"))
    for name, cx, counts, glab in terms:
        b.append(rect(cx - 45, 320, 90, 28, "b4", 6))
        b.append(text(cx, 339, name, "small chip-text", "middle"))
        b.append(f'<circle class="node" cx="{cx}" cy="292" r="12"/>')
        b.append(text(cx, 296, "⊗", "small", "middle"))
        b.append(arrow(cx, 318, cx, 306))
        b.append(f'<line class="link" x1="{cx + 10}" y1="298" x2="{cx + 60}" y2="370"/>')
        b += mini_hist(cx - 34, 220, counts)
        b.append(arrow(cx, 278, cx, 268))
        b.append(rect(cx - 55, 150, 110, 44, "net", 6))
        b.append(text(cx, 170, "feed-forward", "small", "middle"))
        b.append(text(cx, 186, "matching net", "small", "middle"))
        b.append(arrow(cx, 216, cx, 196))
        b.append(f'<circle class="node" cx="{cx}" cy="112" r="16"/>')
        b.append(text(cx, 116, "z₁" if cx < 300 else "z₂", "small", "middle"))
        b.append(arrow(cx, 148, cx, 130))
        b.append(arrow(cx + 12, 101, 290 + (-12 if cx < 300 else 12), 52))
    b.append(text(290, 214, "same weights for every query term", "muted small", "middle"))
    b.append(text(118, 250, "histogram", "muted small", "end"))
    b.append(text(118, 290, "cosine with", "muted small", "end"))
    b.append(text(118, 304, "every doc term", "muted small", "end"))
    # gating
    b.append(rect(560, 150, 170, 94, "gate", 6))
    b.append(text(645, 172, "term gating", "small title", "middle"))
    b.append(text(645, 192, "gᵢ = softmaxᵢ(w · xᵢ)", "small", "middle"))
    b.append(text(645, 216, "input xᵢ: each query term's", "muted small", "middle"))
    b.append(text(645, 231, "IDF or term vector", "muted small", "middle"))
    for name, cx, counts, glab in terms:
        b.append(text(cx + (-28 if cx < 300 else 28), 80, glab, "muted small", "end" if cx < 300 else "start"))
    b.append(f'<circle class="node" cx="290" cy="38" r="20"/>')
    b.append(text(290, 43, "Σ", "title", "middle"))
    b.append(text(318, 24, "s = Σᵢ gᵢ zᵢ", "small"))
    b.append(arrow(560, 168, 309, 46))
    return svg(760, 410, "\n".join(b),
               "DRMM for the query bitcoin news: each query term gets a matching histogram against the document, a shared feed-forward net turns it into a score, and IDF-based gates weight the scores into a sum", EXTRA)


if __name__ == "__main__":
    write_all(OUT, [
        ("drmm-two-approaches.svg", fig_two_approaches),
        ("drmm-histogram.svg", fig_histogram),
        ("drmm-arch.svg", fig_drmm),
    ])
