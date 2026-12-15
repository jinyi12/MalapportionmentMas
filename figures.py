"""Regenerate the article figures from the same inputs as analysis.py."""

import argparse
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import PercentFormatter

from analysis import INPUT, ordered, recount
from sampler import HERE, LEVELS, load

INK, MUTED, RULE = "#292524", "#57534e", "#e7e5e4"
BLUE, GOLD = "#225f83", "#905114"
LIGHT_BLUE, LIGHT_GOLD = "#bddbea", "#f4d8ad"
PLUM, LIGHT_PLUM, NEUTRAL = "#6b3e6c", "#dcc8dc", "#ece9e3"
ARROW = {"arrowstyle": "->", "mutation_scale": 9, "lw": .9, "color": MUTED,
         "shrinkA": 0, "shrinkB": 0}
TITLE = {"size": 13, "weight": 500, "ha": "center", "va": "baseline"}


def style():
    for weight in ("Regular", "Medium", "SemiBold"):
        font_manager.fontManager.addfont(HERE / "fonts" / f"Geist-{weight}.ttf")
    mpl.rcParams.update({
        "font.family": "Geist",
        "font.size": 12, "mathtext.fontset": "cm", "text.color": INK,
        "svg.fonttype": "path", "svg.hashsalt": "ge15",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.spines.left": False, "axes.spines.bottom": False,
        "axes.edgecolor": MUTED, "axes.linewidth": .8, "axes.labelcolor": MUTED,
        "axes.labelsize": 12, "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.axisbelow": True, "xtick.major.size": 0, "ytick.major.size": 0,
        "axes.labelpad": 9, "grid.color": RULE, "grid.linewidth": .7,
        "lines.linewidth": 1.5, "legend.frameon": False, "legend.fontsize": 12,
        "legend.handlelength": 1, "legend.handleheight": 2 / 3,
        "legend.handletextpad": .4, "xtick.labelsize": 11, "ytick.labelsize": 11,
    })


def plate(width, height):
    return plt.figure(figsize=(width / 72, height / 72), dpi=72, facecolor="none")


def flush(fig, artists):
    """Left edge in px of the leftmost artist: the y-axis labels a heading aligns with."""
    renderer = fig.canvas.get_renderer()
    return round(min(a.get_tightbbox(renderer).x0 for a in artists))


def head(fig, x, text, handles=(), labels=()):
    """Write the quantity heading at the top left and a one-row legend under it, from x px."""
    w, h = fig.get_size_inches() * 72
    fig.text(x / w, 1 - 3 / h, text, va="top")
    if handles:
        fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(x / w, 1 - 23 / h),
                   ncols=len(handles), borderpad=0, borderaxespad=0, columnspacing=1.2)


def leader(ax, text, xy, xytext, color=INK, relpos=(.5, .5), **kw):
    """Label at xytext joined to xy by a hairline that ends in a dot."""
    ax.annotate(text, xy, xytext, color=color, zorder=8, **kw, arrowprops={
        "arrowstyle": "-", "color": MUTED, "lw": .6, "shrinkA": 2, "shrinkB": 0,
        "relpos": relpos})
    ax.plot(*xy, "o", ms=2, color=MUTED, zorder=8)


def country(compact, draws=None):
    roll = pd.read_csv(INPUT / "seats.csv")
    states = roll.groupby("state").electors.mean().sort_values(ascending=False)
    w, h = (350, 466) if compact else (660, 446)
    fig = plate(w, h)
    left = 104
    ax = fig.add_axes([left/w, 30/h, (w-left-14)/w, 1-80/h])
    x = roll.electors / 1000
    ax.set(xlim=(0, 315), ylim=(15.55, -0.55), yticks=[], xticks=range(0, 301, 100 if compact else 50))
    ax.grid(axis="x")
    ax.axvline(x.mean(), color=MUTED, dashes=(3, 3), lw=1)
    names = []
    for y, (state, mean) in enumerate(states.items()):
        subset = x[roll.state == state]
        names.append(ax.annotate(state.replace("W.P. ", ""), (0, y), (-8, 0), va="center", ha="right",
                                 textcoords="offset points", annotation_clip=False))
        ax.hlines(y, subset.min(), subset.max(), color="#cad6dd", lw=1)
        ax.plot(subset, [y]*len(subset), "|", color=BLUE, ms=10, mew=1.5, alpha=.84)
        ax.plot(mean/1000, y, "D", color=GOLD, ms=5.7, mec="white", mew=.6)
        if state == "Selangor":
            ax.annotate("Bangi", (subset.max(), y), (-6, 0), va="center", ha="right",
                        textcoords="offset points", color=BLUE,
                        bbox={"facecolor": "white", "pad": .6, "edgecolor": "none"})
        if state == "Sarawak":
            ax.annotate("Igan", (subset.min(), y), (0, 7), va="bottom", ha="center",
                        textcoords="offset points", color=BLUE)
    head(fig, flush(fig, names), "Registered electors per seat, thousands",
         [Line2D([], [], ls="", marker="|", ms=10, mew=1.5, color=BLUE),
          Line2D([], [], ls="", marker="D", ms=5, color=GOLD),
          Line2D([], [], dashes=(3, 3), lw=1, color=MUTED)],
         ["GE15 seat", "State mean", "National mean"])
    return fig


def matches(compact, draws):
    g = load("Selangor")
    base = abs(g.k * ordered(g.initial, g) - g.pop.sum()).sum()
    w, h = (350, 267) if compact else (660, 284)
    fig = plate(w, h)
    ax = fig.add_axes([30/w, 42/h, 1-42/w, 1-92/h])
    seats = np.arange(15, 22)
    at_ge15 = []
    for j, pct in enumerate([25, 50]):
        plans = draws[f"Selangor_{pct}_maps"]
        t = abs(g.k * ordered(plans, g) - g.pop.sum()).sum(axis=-1)
        group = plans[1000 * abs(t - base) <= 2 * g.pop.sum() * g.k]
        ph = recount(group)[0]
        assert np.isin(ph, seats).all()
        share = np.bincount(ph, minlength=22)[seats] / len(ph)
        ax.bar(seats + (j-.5)*.35, share, width=.32, color=(PLUM, LIGHT_PLUM)[j],
               edgecolor=PLUM, lw=.8, label=f"{pct}% allowance")
        at_ge15.append(share[1])
    ax.set(xticks=seats, xlim=(14.5, 21.5), ylim=(0, .42),
           xlabel="Seats with an ordinary-vote lead for PH")
    ax.set_yticks(np.arange(0, .41, .1))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.grid(axis="y")
    ax.spines.bottom.set_visible(True)
    leader(ax, "GE15", (16, max(at_ge15)), (16, .19), ha="center", va="bottom")
    head(fig, flush(fig, [ax.yaxis]), "Share of matched draws", *ax.get_legend_handles_labels())
    return fig


def tilts(compact, draws):
    g = load("Sarawak")
    n = g.pop.sum()
    observed = abs(g.k * ordered(g.initial, g) - n).sum() / (2 * g.k * n)
    values = draws["Sarawak_25_tilt"] / (2 * g.k * n)
    w, h = (350, 300) if compact else (660, 310)
    fig = plate(w, h)
    ax = fig.add_axes([29/w, 42/h, 1-45/w, 1-68/h])
    bottom, top = -5.15, .96
    ax.set_ylim(bottom, top)
    row = ax.bbox.height / (top - bottom)  # px per row
    bins = np.arange(.05, .305, .0025)
    for i, level in enumerate(LEVELS):
        x = values[:, i, :].ravel()
        freq = np.histogram(x, bins)[0] / len(x)
        assert np.isclose(freq.sum(), 1)
        a, b = np.flatnonzero(12 * freq * row >= .5)[[0, -1]]  # outline bins at least .5 px tall
        ax.stairs(-i + 12*freq, bins, baseline=-i, fill=True, color=LIGHT_BLUE, lw=0)
        ax.stairs(-i + 12*freq[a:b+1], bins[a:b+2], baseline=-i, color=BLUE)
    ax.axvline(observed, dashes=(3, 3), lw=1, color=GOLD)
    ax.text(observed, .99, "GE15", ha="center", va="bottom", color=GOLD)
    ax.set(xlim=(.05, .30), yticks=-np.arange(len(LEVELS)),
           yticklabels=list(LEVELS), xlabel=r"Sarawak malapportionment index $D_s$")
    ax.set_xticks(np.arange(.05, .31, .05))
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.grid(axis="y")
    head(fig, flush(fig, [ax.yaxis]), r"$\lambda$")
    return fig


def gap(compact, draws=None):
    roll = pd.read_csv(INPUT / "seats.csv")
    s = roll.sort_values("electors", ascending=False).reset_index(drop=True)
    k = len(s)
    n = int(s.electors.sum())
    cx = np.concatenate([[0.0], np.arange(1, k + 1) / k])
    cy = np.concatenate([[0.0], np.cumsum(s.electors) / n])
    above = int((s.electors > n / k).sum())
    x_d = float(cx[above])
    d_val = float(cy[above]) - x_d

    st = (roll.groupby("state")
          .agg(electors=("electors", "sum"), seats=("electors", "count"))
          .reset_index())
    st["mean"] = st.electors / st.seats
    st = st.sort_values("mean", ascending=False).reset_index(drop=True)
    scx = np.concatenate([[0.0], np.cumsum(st.seats) / k])
    scy = np.concatenate([[0.0], np.cumsum(st.electors) / n])
    s_idx = int(np.argmax(scy - scx))
    x_s = float(scx[s_idx])
    state_bound = float(scy[s_idx]) - x_s

    assert k == 222 and n == 21_173_638
    assert above == 92
    assert round(d_val, 5) == 0.18042
    assert abs(d_val - 0.5 * np.abs(s.electors / n - 1 / k).sum()) < 1e-12
    assert round(state_bound, 5) == 0.11174
    assert abs(state_bound - 0.5 * np.abs(st.electors / n - st.seats / k).sum()) < 1e-12
    assert st.iloc[0]["state"] == "Selangor"
    assert s.iloc[0]["parlimen"].endswith("Bangi")

    # Plot the share of electors minus the share of seats, so that D is the height of the
    # blue peak and the state bound the height of the ochre one.
    w, h = (350, 330) if compact else (660, 380)
    fig = plate(w, h)
    ax = fig.add_axes([30/w, 46/h, (w-46)/w, (h-78)/h])
    top = .2
    ax.set(xlim=(0, 1), ylim=(0, top))
    W, H = ax.bbox.width, ax.bbox.height

    def seats(x):
        return np.interp(x, cx, cy) - x

    def states(x):
        return np.interp(x, scx, scy) - x

    ax.fill_between(cx, 0, states(cx), color=LIGHT_GOLD, alpha=.55, lw=0, zorder=1)
    ax.fill_between(cx, states(cx), seats(cx), color=LIGHT_BLUE, alpha=.55, lw=0, zorder=1)
    ax.plot(scx, scy - scx, color=GOLD, zorder=3)
    ax.plot(scx[1:-1], (scy - scx)[1:-1], "o", ms=3.5, color=GOLD, mec="white", mew=.5, zorder=4)
    ax.plot(cx, cy - cx, color=BLUE, zorder=4)
    ax.spines.bottom.set_visible(True)

    pair = {**ARROW, "arrowstyle": "<->"}
    ax.annotate("", (x_d, d_val), (x_d, 0), arrowprops={**pair, "color": BLUE}, zorder=6)
    ax.annotate("", (x_s, state_bound), (x_s, 0), arrowprops={**pair, "color": GOLD}, zorder=6)
    ax.text(x_d - .012, d_val / 2, "$D$", color=BLUE, ha="right", va="center", zorder=7)
    ax.text(x_s + .012, (.68 if compact else .5) * state_bound, "Whole states", color=GOLD,
            va="center", zorder=7)

    def inside(text, lower, upper, lo, hi):
        """Centre text where its box clears both edges of a band by the most, for lo < x < hi."""
        label = ax.text(0, 0, text, ha="center", va="center", linespacing=1.25, zorder=7)
        box = label.get_window_extent(fig.canvas.get_renderer())
        half, tall = box.width / W / 2, box.height / H * top
        room, xc, yc = max((upper(xs).min() - lower(xs).max(), xs.mean(),
                            (upper(xs).min() + lower(xs).max()) / 2)
                           for xs in (np.linspace(x - half, x + half, 40)
                                      for x in np.linspace(lo + half, hi - half, 80)))
        assert room - tall > 12 / H * top, text  # at least 6 px above and below
        label.set(x=xc, y=yc)

    removed = "Removed by equal seats\nwithin each state"
    if compact:
        leader(ax, removed, (.62, (seats(.62) + states(.62)) / 2), (.97, .197), ha="right", va="top",
               relpos=(.3, 0), linespacing=1.25)
        inside("Fixed by the\nseats each state\nreceives", lambda x: 0 * x,
               lambda x: np.minimum(states(x), .6 * state_bound), x_s + .012, .97)
    else:
        inside(removed, states, seats, x_d + .015, .97)
        inside("Fixed by the seats\neach state receives", lambda x: 0 * x, states, .16, x_d - .06)
    leader(ax, "National average", (x_d, d_val), (x_d - .07, d_val + .009), ha="right",
           va="center", relpos=(1, .5))
    leader(ax, "Bangi", (cx[1], cy[1] - cx[1]), (.03, .125), color=BLUE, relpos=(.2, 0))
    ax.text(.065, .018, "Selangor", color=GOLD, va="center", zorder=7)

    ax.set(xticks=np.linspace(0, 1, 6), yticks=np.arange(0, .21, .05),
           xlabel="Cumulative share of seats")
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.grid()
    head(fig, flush(fig, [ax.yaxis]), "Share of electors minus share of seats")
    return fig


def trees(compact, draws=None):
    def count_spanning_trees(n_nodes, edges):
        from itertools import combinations
        count = 0
        for sub in combinations(edges, n_nodes - 1):
            adj = {v: [] for v in range(n_nodes)}
            for u, v in sub:
                adj[u].append(v)
                adj[v].append(u)
            seen = {0}
            stack = [0]
            while stack:
                cur = stack.pop()
                for nxt in adj[cur]:
                    if nxt not in seen:
                        seen.add(nxt)
                        stack.append(nxt)
            if len(seen) == n_nodes:
                count += 1
        return count

    p4_edges = [(0, 1), (1, 2), (2, 3)]
    c4_edges = [(0, 1), (1, 3), (3, 2), (2, 0)]
    assert count_spanning_trees(4, p4_edges) == 1
    assert count_spanning_trees(4, c4_edges) == 4
    for idx in range(4):
        kept = [e for j, e in enumerate(c4_edges) if j != idx]
        assert count_spanning_trees(4, kept) == 1

    # Pixel layout: pitch s and unit u of the cells; left edges and bottoms of the two groups.
    if compact:
        w, h, s, u = 350, 156, 34, 29
        line_x0, line_y0, sq_x0, sq_dx, sq_y0 = 110, 101, 16, 85, 5
    else:
        w, h, s, u = 660, 104, 40, 34
        line_x0, line_y0, sq_x0, sq_dx, sq_y0 = 24, 45, 238, 108, 5
    fig = plate(w, h)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, w), ylim=(0, h))
    ax.set_axis_off()

    def draw_unit(x, y):
        ax.add_patch(Rectangle((x, y), u, u, facecolor=NEUTRAL, edgecolor="none", zorder=1))
        ax.plot(x + u/2, y + u/2, "o", ms=4, color=BLUE, zorder=4)
        return x + u/2, y + u/2

    def edge(p, q, **kw):
        ax.plot([p[0], q[0]], [p[1], q[1]], solid_capstyle="round", zorder=3, **kw)

    line = [draw_unit(line_x0 + i*s, line_y0) for i in range(4)]
    for p, q in zip(line, line[1:]):
        edge(p, q, color=BLUE)
    ax.text(line_x0 + (3*s + u)/2, line_y0 + u + 10, "1 spanning tree", **TITLE)

    for j in range(4):
        bx = sq_x0 + j*sq_dx
        # Order: top-left (0), top-right (1), bottom-left (2), bottom-right (3)
        pts = [draw_unit(bx, sq_y0 + s), draw_unit(bx + s, sq_y0 + s),
               draw_unit(bx, sq_y0), draw_unit(bx + s, sq_y0)]
        for i, (a, b) in enumerate(c4_edges):
            if i == j:
                edge(pts[a], pts[b], color=MUTED, alpha=.5, lw=1, dashes=(3, 3))
            else:
                edge(pts[a], pts[b], color=BLUE)
    ax.text(sq_x0 + (3*sq_dx + s + u)/2, sq_y0 + s + u + 10, "4 spanning trees", **TITLE)
    return fig


def recom(compact, draws=None):
    all_cells = {(r, c) for r in range(4) for c in range(4)}
    a_set = {(0, 0), (0, 1), (1, 0), (1, 1)}
    b_set = {(0, 2), (0, 3), (1, 2), (1, 3)}
    n1_set = {(2, 0), (2, 1), (3, 0), (3, 1)}
    n2_set = {(2, 2), (2, 3), (3, 2), (3, 3)}
    u_set = a_set | b_set
    c_set = {(0, 0), (0, 1), (0, 2), (1, 0)}
    f_set = {(1, 1), (1, 2), (1, 3), (0, 3)}

    def is_connected(cells, edges=None):
        adj = {v: [] for v in cells}
        if edges is None:
            for r, c in cells:
                for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    nb = (r + dr, c + dc)
                    if nb in cells:
                        adj[r, c].append(nb)
        else:
            for u, v in edges:
                adj[u].append(v)
                adj[v].append(u)
        start = next(iter(cells))
        seen = {start}
        stack = [start]
        while stack:
            cur = stack.pop()
            for nxt in adj[cur]:
                if nxt not in seen:
                    seen.add(nxt)
                    stack.append(nxt)
        return len(seen) == len(cells)

    tree_c = [((1, 0), (0, 0)), ((0, 0), (0, 1)), ((0, 1), (0, 2))]
    tree_f = [((1, 1), (1, 2)), ((1, 2), (1, 3)), ((1, 3), (0, 3))]
    cut_edge = ((0, 1), (1, 1))
    tree_u = tree_c + [cut_edge] + tree_f

    assert a_set | b_set | n1_set | n2_set == all_cells
    assert all(len(s) == 4 and is_connected(s) for s in (a_set, b_set, n1_set, n2_set, c_set, f_set))
    assert c_set | f_set == u_set and not (c_set & f_set)
    assert {frozenset(c_set), frozenset(f_set)} != {frozenset(a_set), frozenset(b_set)}
    assert len(tree_u) == len(u_set) - 1
    assert all(abs(u[0] - v[0]) + abs(u[1] - v[1]) == 1 and u in u_set and v in u_set
               for u, v in tree_u)
    assert is_connected(u_set, tree_u)
    assert is_connected(c_set, tree_c) and is_connected(f_set, tree_f)

    # Pixel layout: cell pitch s and the bottom-left corner of each 4 by 4 panel.
    if compact:
        w, h, s = 350, 364, 35
        origins = [(13, 200), (197, 200), (13, 5), (197, 5)]
    else:
        w, h, s = 660, 160, 32
        origins = [(14 + i * 168, 5) for i in range(4)]
    side = 4 * s
    fig = plate(w, h)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, w), ylim=(0, h))
    ax.set_axis_off()

    def cell_center(ox, oy, cell):
        r, c = cell
        return ox + (c + .5) * s, oy + (3.5 - r) * s

    def draw_seat(ox, oy, cells, fill, border, lw=1.4):
        for r, c in cells:
            x, y = ox + c * s, oy + (3 - r) * s
            ax.add_patch(Rectangle((x + 1, y + 1), s - 2, s - 2, facecolor=fill,
                                   edgecolor="none", zorder=1))
            for (dr, dc), xs, ys in (((-1, 0), (x, x + s), (y + s, y + s)),
                                     ((1, 0), (x, x + s), (y, y)),
                                     ((0, -1), (x, x), (y, y + s)),
                                     ((0, 1), (x + s, x + s), (y, y + s))):
                if (r + dr, c + dc) not in cells:
                    ax.plot(xs, ys, color=border, lw=lw, solid_capstyle="projecting", zorder=3)

    def name(ox, oy, cell, text, color):
        ax.text(*cell_center(ox, oy, cell), text, color=color, ha="center", va="center_baseline",
                zorder=6)

    def link(ox, oy, u, v, **kw):
        (x1, y1), (x2, y2) = cell_center(ox, oy, u), cell_center(ox, oy, v)
        ax.plot([x1, x2], [y1, y2], solid_capstyle="round", zorder=4, **kw)
        return (x1 + x2) / 2, (y1 + y2) / 2

    titles = ["Draw an edge", "Merge", "Draw a tree", "Cut one edge"]
    for idx, ((ox, oy), title) in enumerate(zip(origins, titles)):
        draw_seat(ox, oy, n1_set, NEUTRAL, "#b8b2aa", lw=1)
        draw_seat(ox, oy, n2_set, NEUTRAL, "#b8b2aa", lw=1)
        if idx == 0:
            draw_seat(ox, oy, a_set, LIGHT_BLUE, BLUE)
            draw_seat(ox, oy, b_set, LIGHT_GOLD, GOLD)
            link(ox, oy, (1, 1), (1, 2), color=INK, marker="o", ms=4)
            name(ox, oy, (0, 0), "$A$", BLUE)
            name(ox, oy, (0, 3), "$B$", GOLD)
        elif idx == 1:
            draw_seat(ox, oy, u_set, "#dce8f0", BLUE)
            name(ox, oy, (0, 0), "$U$", BLUE)
        elif idx == 2:
            draw_seat(ox, oy, u_set, "#dce8f0", BLUE)
            for u, v in tree_u:
                link(ox, oy, u, v, color=BLUE, marker="o", ms=4)
        else:
            draw_seat(ox, oy, c_set, LIGHT_BLUE, BLUE)
            draw_seat(ox, oy, f_set, LIGHT_GOLD, GOLD)
            mx, my = link(ox, oy, *cut_edge, color=INK, lw=1, dashes=(2.5, 2.5))
            d = 4
            ax.plot([mx - d, mx + d], [my - d, my + d], color=INK, zorder=7)
            ax.plot([mx - d, mx + d], [my + d, my - d], color=INK, zorder=7)
            name(ox, oy, (0, 0), "$C$", BLUE)
            name(ox, oy, (0, 3), "$F$", GOLD)
        ax.text(ox + side / 2, oy + side + 10, title, **TITLE)

    steps = [(0, 1), (2, 3)] if compact else [(0, 1), (1, 2), (2, 3)]
    for i, j in steps:
        (x1, y1), (x2, _) = origins[i], origins[j]
        ax.annotate("", (x2 - 8, y1 + side / 2), (x1 + side + 8, y1 + side / 2), arrowprops=ARROW)
    if compact:
        # Elbow from under step 2 to the title of step 3.
        x2, x3 = origins[1][0] + side / 2, origins[2][0] + side / 2
        y_top, y_mid = origins[1][1] - 6, origins[1][1] - 18
        ax.plot([x2, x2, x3], [y_top, y_mid, y_mid], color=MUTED, lw=.9, solid_joinstyle="miter")
        ax.annotate("", (x3, origins[2][1] + side + 26), (x3, y_mid), arrowprops=ARROW)
    return fig


def proposal(compact, draws=None):
    df = pd.read_csv(INPUT / "sarawak.csv")
    name_col = df.columns[3]
    old_col = df.columns[4]
    new_col = df.columns[7]

    k = len(df)
    n_old = int(df[old_col].sum())
    n_new = int(df[new_col].sum())
    mean = n_old / k
    r_old = float(df[old_col].max() / df[old_col].min())
    r_new = float(df[new_col].max() / df[new_col].min())
    d_old = float(0.5 * np.abs(df[old_col] / n_old - 1 / k).sum())
    d_new = float(0.5 * np.abs(df[new_col] / n_new - 1 / k).sum())

    igan = df[df[name_col] == "IGAN"].iloc[0]
    assert k == 31
    assert n_old == 2_037_648 and n_new == 2_037_648
    assert int(igan[old_col]) == 29_509 and int(igan[new_col]) == 36_964
    assert df.loc[df[old_col].idxmin(), name_col] == "IGAN"
    assert df.loc[df[new_col].idxmin(), name_col] == "LUBOK ANTU"
    assert df.loc[df[old_col].idxmax(), name_col] == "MIRI"
    assert df.loc[df[new_col].idxmax(), name_col] == "MIRI"
    assert round(r_old, 2) == 5.11 and round(r_new, 2) == 5.57
    assert round(d_old * 100, 2) == 21.10 and round(d_new * 100, 2) == 20.22

    df = df.sort_values(old_col, ascending=False).reset_index(drop=True)
    w, h = (350, 590) if compact else (660, 590)
    fig = plate(w, h)
    left = 122
    ax = fig.add_axes([left/w, 30/h, (w-left-14)/w, 1-80/h])
    ax.set(xlim=(0, 170), ylim=(k - .45, -.55), yticks=[],
           xticks=range(0, 161, 40 if compact else 20))
    ax.grid(axis="x")
    ax.axvline(mean / 1000, color=MUTED, dashes=(3, 3), lw=1, zorder=2)

    ends = {"IGAN": BLUE, "LUBOK ANTU": BLUE, "MIRI": GOLD}
    names = []
    for y, row in df.iterrows():
        raw = row[name_col]
        col = ends.get(raw, MUTED)
        label = "Igan (Batang Lassa)" if raw == "IGAN" else raw.title()
        names.append(ax.annotate(label, (0, y), (-8, 0), va="center", ha="right",
                                 textcoords="offset points", color=ends.get(raw, INK),
                                 annotation_clip=False))
        x_old, x_new = row[old_col] / 1000, row[new_col] / 1000
        alpha = 1 if raw in ends else .72
        ax.plot([x_old, x_new], [y, y], color=col if raw in ends else RULE, zorder=2)
        ax.plot(x_old, y, "o", ms=4.8, mfc="white", mec=col, mew=1.25, alpha=alpha, zorder=3)
        ax.plot(x_new, y, "o", ms=4.8, mfc=col, mec=col, mew=.6, alpha=alpha, zorder=4)

    # Offsets in px, converted to thousands of electors. A marker has a 3 px radius, and each
    # end label sits 10 px from the nearest marker.
    px = 170 / ax.bbox.width
    small = df[df[name_col].isin(["IGAN", "LUBOK ANTU"])]
    xb = small[[old_col, new_col]].to_numpy().max() / 1000 + 9 * px
    y0, y1 = small.index.min() - .25, small.index.max() + .25
    ax.plot([xb - 3*px, xb, xb, xb - 3*px], [y0, y0, y1, y1], color=MUTED, lw=.6,
            solid_joinstyle="miter")
    ax.text(xb + 4*px, (y0 + y1) / 2, "Smallest", va="center_baseline", color=BLUE, zorder=5,
            bbox={"facecolor": "white", "pad": 1, "edgecolor": "none"})
    miri = df.index[df[name_col] == "MIRI"][0]
    x_miri = df.loc[miri, [old_col, new_col]].min() / 1000
    ax.text(x_miri - 13*px, miri, "Largest", ha="right", va="center_baseline", color=GOLD)

    head(fig, flush(fig, names), "Registered electors per seat, thousands",
         [Line2D([], [], ls="", marker="o", ms=5, mfc="white", mec=MUTED, mew=1.25),
          Line2D([], [], ls="", marker="o", ms=5, mfc=MUTED, mec=MUTED),
          Line2D([], [], dashes=(3, 3), lw=1, color=MUTED)],
         ["Old boundaries", "First proposal", "State mean"])
    return fig


if __name__ == "__main__":
    from maps import MAPS

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "figures")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    style()
    plots = [("country", country), ("gap", gap), ("trees", trees), ("leads", matches),
             ("recom", recom), ("tilts", tilts), ("proposal", proposal), *MAPS]
    with np.load(HERE / "draws.npz") as data:
        for small in [False, True]:
            for name, draw in plots:
                fig = draw(small, data)
                file = args.out / (name + ("-small" if small else "") + ".svg")
                fig.savefig(file, metadata={"Date": None}, transparent=True)
                plt.close(fig)
