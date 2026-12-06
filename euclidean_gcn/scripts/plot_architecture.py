"""One diagram for both models: the Euclidean GCN and the hyperbolic GCN (HGCN) share one architecture; only the geometry differs.

Writes euclidean_gcn/figures/model_architecture.png (and .pdf). No data is read: it is a drawing of the model, not a result.

Layout: columns are the five stages of the model (input, graph layer 1, graph layer 2, embedding, decoder + loss).
Rows are: what is the same in both (grey), what the Euclidean GCN does (blue), what the hyperbolic model does (orange).
Facts come from scripts/gcn_lib.py, scripts/euclid_patch.py, RESULTS.md and HGCN/hgcn.py, HGCN/hgcn.yaml
and the HGCN paper (Chami et al. 2019).

Usage (from euclidean_gcn/):  .venv\\Scripts\\python.exe scripts\\plot_architecture.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np   # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch   # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "figures"
OUT.mkdir(parents=True, exist_ok=True)

BLUE, ORANGE, GREY, DARK = "#0072B2", "#D55E00", "#6b6b6b", "#222222"
BLUE_BG, ORANGE_BG, GREY_BG = "#e8f2fa", "#fdeee3", "#f1f1f1"

# ----------------------------------------------------------------------------------------- layout (data units)
X0, CW, GAP = 22.0, 28.5, 3.0                      # first column x, column width, gap
COLS = [X0 + i * (CW + GAP) for i in range(5)]
ROWS = {"same": (66.0, 27.0), "euc": (34.0, 29.0), "hyp": (3.0, 29.0)}   # (y bottom, height)
HEAD_Y = 99.0


def box(ax, x, y, w, h, fc, ec, lw=1.6):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.0,rounding_size=1.2", fc=fc, ec=ec, lw=lw))


def txt(ax, x, y, s, size=13.5, color=DARK, weight="normal", ha="center", va="center", **kw):
    ax.text(x, y, s, fontsize=size, color=color, weight=weight, ha=ha, va=va, linespacing=1.35, **kw)


def cell(ax, col, row, fc, ec, title, body, body_y=None):
    y, h = ROWS[row]
    x = COLS[col]
    box(ax, x, y, CW, h, fc, ec)
    txt(ax, x + CW / 2, y + h - 3.2, title, size=14.5, weight="bold", color=ec if ec != GREY else DARK)
    if body:
        txt(ax, x + CW / 2, body_y if body_y is not None else y + h / 2 - 2.0, body)


def arrow(ax, x1, y1, x2, y2, color=DARK, lw=2.2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=18, lw=lw, color=color, shrinkA=0, shrinkB=0))


# ----------------------------------------------------------------------------------------- mini illustrations
def geodesic(u, v, n=60):
    """Points on the hyperbolic geodesic between two points of the Poincare disk (arc orthogonal to the unit circle)."""
    u, v = np.asarray(u, float), np.asarray(v, float)
    a = np.array([2 * u, 2 * v])
    b = np.array([u @ u + 1, v @ v + 1])
    if abs(np.linalg.det(a)) < 1e-6:                           # through the origin: a straight line
        return np.c_[np.linspace(u[0], v[0], n), np.linspace(u[1], v[1], n)]
    c = np.linalg.solve(a, b)
    rad = np.sqrt(c @ c - 1)
    a1, a2 = np.arctan2(*(u - c)[::-1]), np.arctan2(*(v - c)[::-1])
    d = (a2 - a1 + np.pi) % (2 * np.pi) - np.pi                # shorter way round
    t = a1 + d * np.linspace(0, 1, n)
    return np.c_[c[0] + rad * np.cos(t), c[1] + rad * np.sin(t)]


# the same 9 "regions" in both pictures: index 0 is a hub
EDGES = [(0, 1), (0, 2), (0, 3), (0, 4), (0, 5), (1, 2), (3, 4), (5, 6), (6, 7), (7, 8), (4, 8)]


def flat_picture(ax, cx, cy, s):
    pts = np.array([[0.0, 0.0], [0.55, 0.35], [-0.5, 0.45], [-0.55, -0.4], [0.2, -0.6], [0.6, -0.25], [0.8, 0.0], [0.85, 0.55], [0.4, 0.8]])
    ax.add_patch(plt.Rectangle((cx - s, cy - s * 0.95), 2 * s, 1.9 * s, fc="white", ec="#9db4cc", lw=1.2))
    for g in np.linspace(-0.75, 0.75, 4):                      # light grid = flat space
        ax.plot([cx - s, cx + s], [cy + g * s * 0.95, cy + g * s * 0.95], color="#dbe6f1", lw=0.8, zorder=1)
        ax.plot([cx + g * s, cx + g * s], [cy - s * 0.95, cy + s * 0.95], color="#dbe6f1", lw=0.8, zorder=1)
    P = np.c_[cx + pts[:, 0] * s * 0.85, cy + pts[:, 1] * s * 0.85]
    for a, b in EDGES:
        ax.plot(*zip(P[a], P[b]), color="#8aa7c2", lw=1.0, zorder=2)
    i, j = 2, 6                                                # the highlighted pair: a straight line
    ax.plot(*zip(P[i], P[j]), color=BLUE, lw=2.4, zorder=3)
    ax.scatter(P[:, 0], P[:, 1], s=26, color=DARK, zorder=4)
    txt(ax, (P[i][0] + P[j][0]) / 2, (P[i][1] + P[j][1]) / 2 + 2.6, "d", size=11, color=BLUE, weight="bold")


def disk_picture(ax, cx, cy, s):
    pts = np.array([[0.0, 0.0], [0.35, 0.2], [-0.3, 0.3], [-0.35, -0.25], [0.15, -0.4],
                    [0.7, -0.35], [0.88, 0.0], [0.8, 0.5], [0.45, 0.78]])
    ax.add_patch(Circle((cx, cy), s, fc="white", ec=ORANGE, lw=1.6, zorder=1))
    for r in (0.3, 0.6, 0.85):                                 # rings = equal hyperbolic distances look squeezed near the edge
        ax.add_patch(Circle((cx, cy), s * r, fc="none", ec="#f0d5c2", lw=0.8, zorder=1))
    P = np.c_[cx + pts[:, 0] * s, cy + pts[:, 1] * s]
    for a, b in EDGES:
        g = geodesic(pts[a], pts[b])
        ax.plot(cx + g[:, 0] * s, cy + g[:, 1] * s, color="#e0a77f", lw=1.0, zorder=2)
    i, j = 2, 6
    g = geodesic(pts[i], pts[j])
    ax.plot(cx + g[:, 0] * s, cy + g[:, 1] * s, color=ORANGE, lw=2.4, zorder=3)
    ax.scatter(P[:, 0], P[:, 1], s=26, color=DARK, zorder=4)
    mid = g[len(g) // 2]
    txt(ax, cx + mid[0] * s, cy + mid[1] * s + 2.8, "d", size=11, color=ORANGE, weight="bold")


# ----------------------------------------------------------------------------------------- figure
def main() -> None:
    fig = plt.figure(figsize=(19, 10.86))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 182)
    ax.set_ylim(-2, 102)
    ax.set_aspect("equal")
    ax.axis("off")

    txt(ax, 91, 99.6, "One architecture, two geometries: Euclidean GCN versus hyperbolic GCN (HGCN)", size=20, weight="bold")
    txt(ax, 91, 95.9, "Same graph network, same data, same size, same loss. Only the space the points live in changes (blue and orange cells).",
        size=14, color="#444")

    # row labels
    for row, fc, ec, lab in [("same", GREY_BG, GREY, "SAME IN\nBOTH"),
                             ("euc", BLUE_BG, BLUE, "EUCLIDEAN\nGCN\n\nflat space"),
                             ("hyp", ORANGE_BG, ORANGE, "HYPERBOLIC\nGCN (HGCN)\n\ncurved space")]:
        y, h = ROWS[row]
        box(ax, 1.0, y, 18.5, h, fc, ec, lw=2.0)
        txt(ax, 10.25, y + h / 2, lab, size=13, weight="bold", color=ec if row != "same" else DARK)

    # ---- shared row
    shared = [
        ("1. Input", "90 brain regions (nodes)\n170 visible edges per graph\n(held-out edges are hidden)\n\nfeatures X = identity:\neach region is a one-hot ID"),
        ("2. Graph layer 1", "a learned linear map, then\neach region averages its\nneighbours' features (Â)\n\n90 → hidden (24)\ndropout 0.25, no activation"),
        ("3. Graph layer 2", "same recipe again, so each\nregion sees 2 hops out\n\nhidden → 3 numbers\nper region"),
        ("4. Embedding", "one point per region\n(3 coordinates each)\n\nlinked regions should\nland close together"),
        ("5. Decoder and loss", "Fermi-Dirac score of a pair:\np = 1/(exp((d² − r)/t) + 1)\nr = 2, t = 1\nmargin loss (0.5): real edges\nversus sampled non-edges"),
    ]
    ys, hs = ROWS["same"]
    for i, (t, b) in enumerate(shared):
        cell(ax, i, "same", GREY_BG, GREY, t, b, body_y=ys + hs / 2 - 2.0)
        if i < 4:
            arrow(ax, COLS[i] + CW + 0.2, ys + hs / 2, COLS[i + 1] - 0.2, ys + hs / 2)
    txt(ax, COLS[4] + CW / 2, ys + 1.5, "scored by AUC / AP on hidden edges", size=11, color="#555", style="italic")

    # ---- Euclidean row
    ye, he = ROWS["euc"]
    euc = [
        ("Use X as is", "90 numbers per region,\nin ordinary flat space\n\nnothing to convert"),
        ("Plain linear algebra", r"$h = \hat{A}\,(X W) + b$" + "\n\nordinary sums and averages\nof vectors"),
        ("Plain linear algebra", r"$z = \hat{A}\,(h W_2) + b_2$" + "\n\noutput z is any point in R³\n(no unit-ball clipping)"),
        ("Flat space", None),
        ("Straight-line distance", r"$d^2 = \|z_i - z_j\|^2$" + "\n\nthe ordinary ruler\n(shortest path = straight line)"),
    ]
    for i, (t, b) in enumerate(euc):
        cell(ax, i, "euc", BLUE_BG, BLUE, t, b, body_y=ye + he / 2 - 1.5)
    flat_picture(ax, COLS[3] + CW / 2, ye + he / 2 - 0.3, 10)
    txt(ax, COLS[3] + CW / 2, ye + 1.6, "R³ drawn as a 2-D slice", size=11, color="#555", style="italic")

    # ---- Hyperbolic row
    yh, hh = ROWS["hyp"]
    hyp = [
        ("Lift to curved surface", "add a 0 'time' coordinate,\nthen exp-map at the origin:\n91 numbers per region that\nsit on the hyperboloid"),
        ("Hyperbolic layer", "linear map and neighbour\naverage, each done as: log-map\nto flat tangent space, do the\nmaths, exp-map back"),
        ("Hyperbolic layer", "same again; output is a point\non the hyperboloid: 3 stored\ncoordinates, only 2 free\n(curvature fixed at −1)"),
        ("Curved space", None),
        ("Curved-space distance", r"$d^2 = \mathrm{arcosh}^2(-\langle z_i, z_j\rangle_{L})$" + "\n\nsquared curved-space distance\n(the shortest path bends)"),
    ]
    for i, (t, b) in enumerate(hyp):
        cell(ax, i, "hyp", ORANGE_BG, ORANGE, t, b, body_y=yh + hh / 2 - 1.5)
    disk_picture(ax, COLS[3] + CW / 2, yh + hh / 2 - 0.3, 10)
    txt(ax, COLS[3] + CW / 2, yh + 1.6, "Poincaré disk view", size=11, color="#555", style="italic")

    # ---- footer
    txt(ax, 91, -0.3,
        "Sizes are matched: 24 hidden units = 2,259 parameters (GCN) versus 2,283 (HGCN). "
        "Same folds, held-out edges, learning rate 0.05, dropout 0.25, weight decay 0.001, early stopping.",
        size=12, color="#444")

    fig.savefig(OUT / "model_architecture.png", dpi=170)
    fig.savefig(OUT / "model_architecture.pdf")
    plt.close(fig)
    print("wrote", OUT / "model_architecture.png")


if __name__ == "__main__":
    main()
