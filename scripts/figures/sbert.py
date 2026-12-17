"""Figures for notes/information-retrieval/2-neural-ranking/07a-sentence-bert.md"""
import math, os
from svgplot import *

OUT = os.path.join(os.path.dirname(__file__), "../../notes/information-retrieval/2-neural-ranking/figures")

EXTRA = """
  .blk { fill: #ffffff; stroke: #1f2328; stroke-width: 1.4; }
  .net { fill: #e9effb; stroke: #2f6fdb; stroke-width: 1.4; }
  .pool { fill: #fdf3e8; stroke: #d9822b; stroke-width: 1.4; }
  .sa { fill: #2f6fdb; } .sb { fill: #d9822b; } .sep { fill: #6b7280; }
  .tok-text { fill: #ffffff; font-weight: 600; }
  .tie { stroke: #6b7280; stroke-width: 1.3; stroke-dasharray: 5 4; fill: none; }
  @media (prefers-color-scheme: dark) {
    .blk { fill: #1d2025; stroke: #e6e6e3; }
    .net { fill: #263450; stroke: #7aa7ff; }
    .pool { fill: #3a2a1a; stroke: #f0a35e; }
    .sa { fill: #7aa7ff; } .sb { fill: #f0a35e; } .sep { fill: #9aa0a8; }
    .tok-text { fill: #16181c; }
    .tie { stroke: #9aa0a8; }
  }
"""

MARK = ('<defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
        '<path class="ahead" d="M0,0 L10,5 L0,10 z"/></marker></defs>')


def rect(x, y, w, h, cls="blk", rx=4):
    return f'<rect class="{cls}" x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}"/>'


def arrow(x1, y1, x2, y2):
    return f'<line class="arrow" x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" marker-end="url(#ah)"/>'


def chip(x, y, w, lab, cls):
    return [rect(x, y, w, 26, cls, 5), text(x + w / 2, y + 17, lab, "small tok-text", "middle")]


# ---------------------------------------------------------------- Fig 1: cross-encoder vs SBERT bi-encoder
def fig_arch():
    b = [MARK]
    # left: cross-encoder
    b.append(text(170, 20, "BERT cross-encoder", "title", "middle"))
    xs = 20
    for lab, w, c in [("[CLS]", 50, "sep"), ("sentence A", 92, "sa"), ("[SEP]", 50, "sep"), ("sentence B", 92, "sb")]:
        b += chip(xs, 300, w, lab, c)
        xs += w + 6
    b.append(rect(30, 190, 280, 70, "net", 8))
    b.append(text(170, 222, "BERT", "small title", "middle"))
    b.append(text(170, 242, "A and B attend to each other", "muted small", "middle"))
    b.append(arrow(170, 298, 170, 262))
    b.append(rect(110, 120, 120, 32, "blk", 6))
    b.append(text(170, 141, "regression head", "small", "middle"))
    b.append(arrow(170, 188, 170, 154))
    b.append(arrow(170, 118, 170, 84))
    b.append(text(170, 76, "similarity score", "small title", "middle"))
    b.append(text(170, 352, "one BERT pass per pair", "muted small", "middle"))
    # right: SBERT
    b.append(text(560, 20, "SBERT bi-encoder", "title", "middle"))
    for cx, lab, cls, out in [(465, "sentence A", "sa", "u"), (655, "sentence B", "sb", "v")]:
        b += chip(cx - 60, 300, 120, f"[CLS] {lab}", cls)
        b.append(rect(cx - 70, 190, 140, 70, "net", 8))
        b.append(text(cx, 222, "BERT", "small title", "middle"))
        b.append(arrow(cx, 298, cx, 262))
        b.append(rect(cx - 55, 140, 110, 30, "pool", 6))
        b.append(text(cx, 160, "pooling (mean)", "small", "middle"))
        b.append(arrow(cx, 188, cx, 172))
        b.append(rect(cx - 20, 96, 40, 26, "blk", 5))
        b.append(text(cx, 114, out, "small title", "middle"))
        b.append(arrow(cx, 138, cx, 124))
        b.append(f'<line class="arrow" x1="{cx}" y1="94" x2="{560 + (-14 if cx < 560 else 14)}" y2="66"/>')
    b.append(f'<line class="tie" x1="537" y1="225" x2="583" y2="225"/>')
    b.append(text(560, 248, "tied", "muted small", "middle"))
    b.append(text(560, 262, "weights", "muted small", "middle"))
    b.append(f'<circle class="node" cx="560" cy="52" r="16"/>')
    b.append(text(560, 56, "cos", "small", "middle"))
    b.append(text(582, 40, "cos(u, v)", "small title"))
    b.append(text(560, 352, "one BERT pass per sentence", "muted small", "middle"))
    return svg(760, 366, "\n".join(b),
               "Left: BERT cross-encoder reads both sentences together and regresses a score. Right: SBERT encodes each sentence separately with shared BERT weights, mean-pools to vectors u and v, and compares them by cosine", EXTRA)


# ---------------------------------------------------------------- Fig 2: number of BERT passes vs collection size
def fig_cost():
    P = Plot(90, 24, 560, 230, (100, 1e6), (2, 12), xlog=True)
    b = [P.axes([100, 1000, 10_000, 100_000, 1_000_000], [2, 4, 6, 8, 10, 12],
                "number of sentences n", "BERT forward passes",
                xfmt=lambda t: {100: "100", 1000: "1k", 10_000: "10k", 100_000: "100k", 1_000_000: "1M"}[t],
                yfmt=lambda t: f"10^{t}".replace("10^2", "10²").replace("10^4", "10⁴").replace("10^6", "10⁶")
                .replace("10^8", "10⁸").replace("10^10", "10¹⁰").replace("10^12", "10¹²"))]
    ns = [10 ** (2 + 4 * i / 200) for i in range(201)]
    b.append(P.line([(n, math.log10(n * (n - 1) / 2)) for n in ns], "s2"))
    b.append(P.line([(n, math.log10(n)) for n in ns], "s1"))
    n = 10_000
    for y, c, lab in [(math.log10(n * (n - 1) / 2), "f2", "≈ 50M passes ≈ 65 h"), (math.log10(n), "f1", "10k passes ≈ 5 s")]:
        b.append(f'<circle class="{c}" cx="{P.X(n):.1f}" cy="{P.Y(y):.1f}" r="5"/>')
        b.append(text(P.X(n) - 12, P.Y(y) - 10, lab, "small", "end"))
    b.append(P.legend_grid([("cross-encoder: every pair, n(n − 1)/2", 2, False), ("bi-encoder: every sentence once, n", 1, False)], cols=2, colw=290))
    return svg(720, 330, "\n".join(b),
               "BERT passes needed to find the most similar pair: n(n-1)/2 for a cross-encoder versus n for a bi-encoder; at 10,000 sentences that's 50 million passes versus 10 thousand", EXTRA)


if __name__ == "__main__":
    write_all(OUT, [
        ("sbert-arch.svg", fig_arch),
        ("sbert-cost.svg", fig_cost),
    ])
