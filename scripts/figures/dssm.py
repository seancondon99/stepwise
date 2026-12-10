"""Figures for notes/information-retrieval/2-neural-ranking/06-dssm.md"""
import math, os
from svgplot import *

OUT = os.path.join(os.path.dirname(__file__), "../../notes/information-retrieval/2-neural-ranking/figures")

EXTRA = """
  .blk { fill: #ffffff; stroke: #1f2328; stroke-width: 1.4; }
  .blk-k { fill: #2f6fdb; fill-opacity: 0.16; stroke: #2f6fdb; stroke-width: 1.4; }
  .blk-fixed { fill: #ececea; stroke: #6b7280; stroke-width: 1.4; stroke-dasharray: 5 3; }
  .chip { fill: #e9effb; stroke: #2f6fdb; stroke-width: 1.2; }
  .chip-shared { fill: #2f6fdb; stroke: #2f6fdb; stroke-width: 1.2; }
  .chip-shared-text { fill: #ffffff; font-weight: 600; }
  .bar1 { fill: #2f6fdb; } .bar2 { fill: #d9822b; } .bar3 { fill: #2e9e6a; } .bar4 { fill: #b0398f; }
  .zero { stroke: #9ca3af; stroke-width: 1; }
  .soft { fill: #fdf3e8; stroke: #d9822b; stroke-width: 1.4; }
  @media (prefers-color-scheme: dark) {
    .blk { fill: #1d2025; stroke: #e6e6e3; }
    .blk-k { fill: #7aa7ff; stroke: #7aa7ff; }
    .blk-fixed { fill: #2a2e34; stroke: #9aa0a8; }
    .chip { fill: #263450; stroke: #7aa7ff; }
    .chip-shared { fill: #7aa7ff; stroke: #7aa7ff; }
    .chip-shared-text { fill: #16181c; }
    .bar1 { fill: #7aa7ff; } .bar2 { fill: #f0a35e; } .bar3 { fill: #5cc495; } .bar4 { fill: #e07cc4; }
    .zero { stroke: #6b7280; }
    .soft { fill: #3a2a1a; stroke: #f0a35e; }
  }
"""

MARK = ('<defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
        '<path class="ahead" d="M0,0 L10,5 L0,10 z"/></marker></defs>')


def rect(x, y, w, h, cls="blk", rx=4):
    return f'<rect class="{cls}" x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}"/>'


def arrow(x1, y1, x2, y2):
    return f'<line class="arrow" x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" marker-end="url(#ah)"/>'


# ---------------------------------------------------------------- Fig 1: SVD block diagram
def fig_svd():
    b = []
    y0 = 40
    # A: terms x docs
    b.append(rect(20, y0, 150, 190))
    b.append(text(95, y0 + 100, "A", "title", "middle"))
    b.append(text(95, y0 + 210, "terms × docs", "muted small", "middle"))
    b.append(text(190, y0 + 100, "=", "title", "middle"))
    # U: terms x r, first k columns shaded
    b.append(rect(210, y0, 120, 190))
    b.append(rect(210, y0, 45, 190, "blk-k", 0))
    b.append(text(270, y0 + 100, "U", "title", "middle"))
    b.append(text(270, y0 + 210, "term → concept", "muted small", "middle"))
    # Sigma
    b.append(rect(350, y0 + 35, 120, 120))
    b.append(rect(350, y0 + 35, 45, 45, "blk-k", 0))
    for i in range(5):
        b.append(f'<circle class="f1" cx="{360 + i * 24:.1f}" cy="{y0 + 45 + i * 24:.1f}" r="{4.2 - i * 0.6:.1f}"/>')
    b.append(text(410, y0 + 175, "concept strength", "muted small", "middle"))
    b.append(text(410, y0 + 190, "σ₁ ≥ σ₂ ≥ …", "muted small", "middle"))
    # V^T: r x docs
    b.append(rect(490, y0 + 35, 150, 120))
    b.append(rect(490, y0 + 35, 150, 45, "blk-k", 0))
    b.append(text(565, y0 + 110, "Vᵀ", "title", "middle"))
    b.append(text(565, y0 + 175, "concept → doc", "muted small", "middle"))
    b.append(text(330, 22, "keep the top k concepts (shaded):  A ≈ Uₖ Σₖ Vₖᵀ", "small", "middle"))
    return svg(660, 270, "\n".join(b), "SVD of the term-document matrix into U, Sigma and V transpose, keeping the top k concepts", EXTRA)


# ---------------------------------------------------------------- Fig 2: AA^T on a toy corpus
TERMS = ["car", "automobile", "gas", "oil", "banana", "apple", "fruit"]
DOCS = [["car", "gas"], ["car", "automobile"], ["automobile", "gas", "oil"], ["car", "oil"],
        ["banana", "fruit"], ["apple", "fruit"], ["apple", "banana", "fruit"]]


def matvec(M, v):
    return [sum(M[i][j] * v[j] for j in range(len(v))) for i in range(len(M))]


def top_eigs(M, k=2, iters=500):
    n, M = len(M), [row[:] for row in M]
    out = []
    for _ in range(k):
        v = [1.0 / math.sqrt(n)] * n
        for _ in range(iters):
            w = matvec(M, v)
            nrm = math.sqrt(sum(x * x for x in w))
            v = [x / nrm for x in w]
        lam = sum(a * b for a, b in zip(v, matvec(M, v)))
        if sum(v) < 0:
            v = [-x for x in v]
        out.append((lam, v))
        M = [[M[i][j] - lam * v[i] * v[j] for j in range(n)] for i in range(n)]  # deflate
    return out


def fig_cooccur():
    A = [[1 if t in d else 0 for d in DOCS] for t in TERMS]
    AAT = [[sum(A[i][d] * A[j][d] for d in range(len(DOCS))) for j in range(len(TERMS))] for i in range(len(TERMS))]
    u = [1.0 if t == "car" else 0.0 for t in TERMS]
    au = matvec(AAT, u)
    eigs = top_eigs(AAT)
    print("AA^T car =", dict(zip(TERMS, au)), " eigenvalues:", [round(l, 2) for l, _ in eigs])
    panels = [("u = \"car\"", u, "bar1"), ("AAᵀ u", au, "bar2"),
              (f"concept 1 (λ = {eigs[0][0]:.1f})", eigs[0][1], "bar3"),
              (f"concept 2 (λ = {eigs[1][0]:.1f})", eigs[1][1], "bar4")]
    b = []
    x0, pw, gap, top, rowh = 100, 140, 18, 44, 24
    for t_i, t in enumerate(TERMS):
        b.append(text(x0 - 10, top + t_i * rowh + 15, t, "small", "end"))
    for p, (title, vals, cls) in enumerate(panels):
        px = x0 + p * (pw + gap)
        b.append(text(px + pw / 2, 22, title, "small title", "middle"))
        mx = max(abs(v) for v in vals)
        b.append(f'<line class="zero" x1="{px}" x2="{px}" y1="{top - 4}" y2="{top + len(TERMS) * rowh}"/>')
        for t_i, v in enumerate(vals):
            w = (pw - 30) * max(v, 0) / mx
            if w > 0.5:
                b.append(rect(px, top + t_i * rowh + 4, w, rowh - 9, cls, 2))
                if p == 1:
                    b.append(text(px + w + 4, top + t_i * rowh + 15, f"{v:g}", "muted small"))
    if p < 3:
        pass
    return svg(x0 + 4 * (pw + gap), top + len(TERMS) * rowh + 12, "\n".join(b),
               "Toy corpus: multiplying the car vector by AA-transpose returns car plus some automobile, gas and oil; the top two eigenvectors are a car concept and a fruit concept", EXTRA)


# ---------------------------------------------------------------- Fig 3: DSSM architecture + softmax training
def tower(cx, label, stacked=False):
    b = []
    layers = [(360, 150, "500k", "blk"), (300, 124, "30k", "blk-fixed"), (240, 92, "300", "blk"),
              (190, 92, "300", "blk"), (140, 70, "128", "blk")]
    for i, (y, w, t, cls) in enumerate(layers):
        if stacked:
            for s in (2, 1):
                b.append(rect(cx - w / 2 + 6 * s, y - 14 - 6 * s, w, 28, "blk"))
        b.append(rect(cx - w / 2, y - 14, w, 28, cls))
        b.append(text(cx, y + 5, t, "small", "middle"))
        if i:
            b.append(arrow(cx, layers[i - 1][0] - 15, cx, y + 15))
    b.append(text(cx, 400, label, "title", "middle"))
    return b


def fig_dssm():
    qx, px, nx = 250, 470, 660
    b = [MARK]
    for y, lab in [(360, "term vector"), (300, "word hashing (fixed)"), (215, "tanh layers"), (140, "concept vector y")]:
        b.append(text(20, y + 5, lab, "muted small"))
    b += tower(qx, "Q")
    b += tower(px, "D⁺ (clicked)")
    b += tower(nx, "D⁻ × 4 (random)", stacked=True)
    for dx, lab in [(px, "R(Q, D⁺)"), (nx, "R(Q, D⁻ⱼ)")]:
        cy = 80
        b.append(f'<circle class="node" cx="{dx}" cy="{cy}" r="16"/>')
        b.append(text(dx, cy + 4, "cos", "small", "middle"))
        b.append(arrow(dx, 125, dx, cy + 18))
        b.append(f'<line class="arrow" x1="{qx + 35}" y1="128" x2="{dx - 14}" y2="{cy + 9}"/>')
        b.append(text(dx + 22, cy + 4, lab, "muted small"))
    b.append(rect(px - 40, 14, nx - px + 140, 34, "soft", 6))
    b.append(text((px + nx) / 2 + 30, 36, "softmax over {D⁺, D⁻₁ … D⁻₄}  →  P(D⁺ | Q)", "small", "middle"))
    for dx in (px, nx):
        b.append(arrow(dx, 63, dx, 50))
    return svg(760, 412, "\n".join(b),
               "DSSM: query and documents go through word hashing and tanh layers to 128-d vectors; cosine scores feed a softmax over the clicked doc and four random docs", EXTRA)


# ---------------------------------------------------------------- Fig 4: word hashing
def grams(w):
    s = f"#{w}#"
    return [s[i:i + 3] for i in range(len(s) - 2)]


def fig_hashing():
    b = [MARK]
    rows = [("good", 40), ("goods", 100)]
    shared = set(grams("good")) & set(grams("goods"))
    for w, y in rows:
        b.append(text(20, y + 5, w, "title"))
        b.append(arrow(80, y, 118, y))
        b.append(text(126, y + 5, f"#{w}#", "small"))
        b.append(arrow(186, y, 224, y))
        for i, g in enumerate(grams(w)):
            x = 236 + i * 62
            sh = g in shared
            b.append(rect(x, y - 13, 52, 26, "chip-shared" if sh else "chip", 6))
            b.append(text(x + 26, y + 5, g, "small chip-shared-text" if sh else "small", "middle"))
    b.append(text(236, 140, f"shared letter trigrams ({len(shared)}): morphological variants land close together", "muted small"))
    b.append(text(236, 160, "500k-word vocabulary → 30,621 trigrams, 22 collisions (0.0044%)", "muted small"))
    return svg(700, 172, "\n".join(b), "Word hashing: good and goods break into letter trigrams and share three of them", EXTRA)


if __name__ == "__main__":
    write_all(OUT, [
        ("dssm-svd.svg", fig_svd),
        ("dssm-cooccur.svg", fig_cooccur),
        ("dssm-arch.svg", fig_dssm),
        ("dssm-hashing.svg", fig_hashing),
    ])
