"""Figures for notes/information-retrieval/1-foundations/04-unbiased-ltr.md"""
import os, random
from svgplot import *

OUT = os.path.join(os.path.dirname(__file__), "../../notes/information-retrieval/1-foundations/figures")

EXTRA = """
  .bar1 { fill: #d9822b; } .bar2 { fill: #2f6fdb; }
  .cell { fill: #ffffff; stroke: #9ca3af; stroke-width: 1.25; }
  .cell-a { fill: #2f6fdb; stroke: #2f6fdb; stroke-width: 1.25; }
  .cell-a-text { fill: #ffffff; font-weight: 600; }
  .eye { fill: #2e9e6a; }
  @media (prefers-color-scheme: dark) {
    .bar1 { fill: #f0a35e; } .bar2 { fill: #7aa7ff; }
    .cell { fill: #1d2025; stroke: #6b7280; }
    .cell-a { fill: #7aa7ff; stroke: #7aa7ff; }
    .cell-a-text { fill: #16181c; }
    .eye { fill: #5cc495; }
  }
"""


# ---------------------------------------------------------------- Fig 1: clicks vs IPS-weighted clicks by rank
def fig_ips_bars():
    rnd = random.Random(3)
    N, ranks = 500, range(1, 11)
    p = {r: 1 / r for r in ranks}                      # examination propensity p_r = 1/r (the paper's eta = 1)
    clicks = {r: sum(rnd.random() < p[r] for _ in range(N)) for r in ranks}
    weighted = {r: clicks[r] / p[r] for r in ranks}
    P = Plot(80, 24, 600, 230, (0.4, 10.6), (0, 700))
    b = [P.axes(list(ranks), [0, 200, 400, 600], "rank where the relevant doc was shown", "count")]
    bw = P.w / 10.2 * 0.36
    for r in ranks:
        for k, (v, cls) in enumerate([(clicks[r], "bar1"), (weighted[r], "bar2")]):
            x = P.X(r) - bw + k * bw
            b.append(f'<rect class="{cls}" x="{x:.1f}" y="{P.Y(min(v, 700)):.1f}" width="{bw - 1:.1f}" height="{P.Y(0) - P.Y(min(v, 700)):.1f}" rx="1.5"/>')
    b.append(P.hline(N))
    b.append(text(P.X(10.55), P.Y(660), f"dashed line = truth: {N} relevant docs at every rank", "muted small", "end"))
    lx, ly = P.x0, P.y0 + P.h + 64
    b.append(f'<rect class="bar1" x="{lx}" y="{ly - 10}" width="14" height="10" rx="1.5"/>')
    b.append(text(lx + 20, ly, "clicks (naive count)", "small"))
    b.append(f'<rect class="bar2" x="{lx + 190}" y="{ly - 10}" width="14" height="10" rx="1.5"/>')
    b.append(text(lx + 210, ly, "each click × 1 / pᵣ  (IPS)", "small"))
    print("clicks", clicks)
    return svg(720, 330, "\n".join(b),
               "500 relevant docs at every rank. Raw clicks fall off with rank; weighting each click by one over the examination probability brings every rank back to about 500", EXTRA)


# ---------------------------------------------------------------- Fig 2: swap intervention
def fig_swap():
    b = []
    size, step = 26, 34

    def column(x, title, a_rank, ctr_label):
        out = [text(x, 22, title, "small title", "middle")]
        for r in range(1, 7):
            y = 30 + r * step
            is_a = r == a_rank
            out.append(f'<rect class="{"cell-a" if is_a else "cell"}" x="{x - 50}" y="{y - size / 2}" width="100" height="{size}" rx="5"/>')
            out.append(text(x - 58, y + 4.5, str(r), "muted small", "end"))
            out.append(text(x, y + 4.5, "doc A" if is_a else "", "small cell-a-text" if is_a else "small", "middle"))
        out.append(text(x, 30 + 7 * step + 4, ctr_label, "small", "middle"))
        return out

    b += column(150, "normal ranking", 1, "CTR(A) = p₁ · c")
    b += column(420, "swap rank 1 ↔ rank 4", 4, "CTR(A) = p₄ · c")
    b.append(text(560, 120, "same doc, same relevance:", "small"))
    b.append(text(560, 140, "c = P(click | examined)", "small"))
    b.append(text(560, 160, "doesn't change", "small"))
    b.append(text(560, 200, "CTR ratio = p₄ / p₁", "title"))
    return svg(760, 30 + 7 * step + 16, "\n".join(b),
               "Swap experiment: moving the top doc to rank 4 changes only its examination probability, so the ratio of click-through rates estimates p4 over p1", EXTRA)


if __name__ == "__main__":
    write_all(OUT, [
        ("ulr-ips-bars.svg", fig_ips_bars),
        ("ulr-swap.svg", fig_swap),
    ])
