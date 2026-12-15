"""Five geographic figures for the Malapportionment in Malaysia essay."""

from __future__ import annotations


import geopandas as gpd
import matplotlib as mpl
import numpy as np
import pandas as pd
import shapely

mpl.use("Agg")
from matplotlib import patheffects
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

from analysis import INPUT, ordered, recount as analysis_recount, votes
from figures import (
    BLUE,
    GOLD,
    INK,
    LIGHT_BLUE,
    LIGHT_GOLD,
    MUTED,
    RULE,
    plate,
)
from sampler import load

LAEA = "+proj=laea +lat_0=4 +lon_0=110 +datum=WGS84 +units=m"
DIVERGE = ["#1b4c68", "#4a86a8", "#a8cbe0", "#f1eee8", "#efd2a6", "#c9853f", "#7f4511"]
PLUM, LIGHT_PLUM, NEUTRAL = "#6b3e6c", "#dcc8dc", "#ece9e3"
PLUM_SEQ = [NEUTRAL, LIGHT_PLUM, "#ba98bb", "#936b94", PLUM]
GRAPH_NEUTRAL = "#efece6"



def _halo(lw: float = 2.2):
    return [patheffects.withStroke(linewidth=lw, foreground="white")]


def _simplify(gdf: gpd.GeoDataFrame, tol_m: float) -> gpd.GeoDataFrame:
    out = gdf.copy()
    out["geometry"] = gpd.GeoSeries(
        shapely.coverage_simplify(gdf.geometry.to_numpy(), tol_m),
        crs=gdf.crs,
        index=gdf.index,
    )
    return out


def _drop_tiny_parts(gdf: gpd.GeoDataFrame, min_area_m2: float) -> gpd.GeoDataFrame:
    """Drop sub-pixel island parts while keeping every row's largest polygon."""
    out = gdf.copy()
    geoms = []
    for geom in out.geometry:
        if geom.geom_type == "MultiPolygon":
            parts = [p for p in geom.geoms if p.area >= min_area_m2]
            if not parts:
                parts = [max(geom.geoms, key=lambda p: p.area)]
            geoms.append(parts[0] if len(parts) == 1 else shapely.MultiPolygon(parts))
        else:
            geoms.append(geom)
    out["geometry"] = gpd.GeoSeries(geoms, crs=out.crs, index=out.index)
    return out


def _inner_borders(gdf: gpd.GeoDataFrame, by) -> gpd.GeoSeries:
    """Borders between groups of a coverage, without the outer coast that a white line would only erode."""
    groups = gdf.dissolve(by).geometry
    coast = groups.union_all().boundary.buffer(1.0)
    return groups.boundary.difference(coast)


def _main_rep_point(geom):
    if geom.geom_type == "MultiPolygon":
        geom = max(geom.geoms, key=lambda p: p.area)
    return geom.representative_point()


def _leader_label(ax, xy, xytext, text, *, ha="center", va="center"):
    """A 12 px place name with a 0.6 px leader ending in a 2 px dot on the target."""
    ax.annotate(
        text,
        xy=xy,
        xytext=xytext,
        ha=ha,
        va=va,
        fontsize=12,
        color=INK,
        path_effects=_halo(),
        arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.6, "shrinkA": 0, "shrinkB": 0},
        zorder=10,
    )
    ax.plot(*xy, "o", ms=2, mfc=MUTED, mec="white", mew=0.6, zorder=11)


def _region(ax, xy, text, *, ha="center", va="center"):
    ax.text(*xy, text, ha=ha, va=va, fontsize=11, color=MUTED, path_effects=_halo(), zorder=10)


def _draw_stepped_legend(fig, rect, colors, edge_labels, *, title=None, outer_edges=False):
    """Class swatches in one row, 8 px tall, edge values below in 11 px and a 12 px heading above."""
    ax = fig.add_axes(rect)
    n = len(colors)
    for i, c in enumerate(colors):
        ax.add_patch(Rectangle((i, 0), 1, 1, facecolor=c, edgecolor="white", lw=0.6))
    ax.add_patch(Rectangle((0, 0), n, 1, facecolor="none", edgecolor=RULE, lw=0.7))
    ax.set_xlim(0, n)
    ax.set_ylim(0, 1)
    ax.set_axis_off()
    if title:
        ax.annotate(title, (n / 2, 1), xytext=(0, 5), textcoords="offset points",
                    ha="center", va="bottom", fontsize=12, color=INK)
    xs = range(0, n + 1) if outer_edges else range(1, n)
    for x, lbl in zip(xs, edge_labels):
        ax.annotate(lbl, (x, 0), xytext=(0, -4), textcoords="offset points",
                    ha="center", va="top", fontsize=11, color=MUTED)


def _ph_unit_leads(plans_2d: np.ndarray, ballots: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-unit strict PH ordinary-vote lead flags and seat totals per plan."""
    ph_col = ballots.columns.get_loc("PH")
    b_np = ballots.to_numpy()
    r, seats_idx = np.where(plans_2d == np.arange(plans_2d.shape[-1]))
    members = plans_2d[r] == seats_idx[:, None]
    scores = members @ b_np
    rival = np.delete(scores, ph_col, axis=1).max(axis=1)
    seat_leads = scores[:, ph_col] > rival
    n_plans = len(plans_2d)
    k = seats_idx.size // n_plans
    counts = seat_leads.reshape(n_plans, k).sum(axis=1)
    unit_leads = np.zeros(plans_2d.shape, dtype=bool)
    for idx in range(n_plans):
        sl = seat_leads[idx * k : (idx + 1) * k]
        mem = members[idx * k : (idx + 1) * k]
        unit_leads[idx] = sl @ mem
    return unit_leads, counts


def _clean_inset_frame(iax):
    iax.set_axis_on()
    iax.set(xlabel="", ylabel="", xticks=[], yticks=[])
    for sp in iax.spines.values():
        sp.set_visible(True)
        sp.set_edgecolor(MUTED)
        sp.set_linewidth(0.8)


def _source_box(ax, xlim, ylim):
    ax.add_patch(Rectangle((xlim[0], ylim[0]), xlim[1] - xlim[0], ylim[1] - ylim[0],
                           facecolor="none", edgecolor=MUTED, lw=0.8, zorder=5))


def _map_axes(fig, x0, y0, wpx, xlim, ylim):
    """Equal-aspect map axes wpx px wide at (x0, y0) px; the height rounds to whole px and ylim widens to fit."""
    w, h = fig.bbox.width, fig.bbox.height
    s = wpx / (xlim[1] - xlim[0])
    hpx = round((ylim[1] - ylim[0]) * s)
    cy = (ylim[0] + ylim[1]) / 2
    ax = fig.add_axes([x0 / w, y0 / h, wpx / w, hpx / h])
    ax.set(xlim=xlim, ylim=(cy - hpx / s / 2, cy + hpx / s / 2), aspect="equal")
    ax.set_axis_off()
    return ax


def nation(compact: bool, draws):
    del draws
    seats_geo = gpd.read_file(INPUT / "seats.geojson").to_crs(LAEA)
    seats_csv = pd.read_csv(INPUT / "seats.csv")
    df = seats_geo.merge(seats_csv, on=["state", "parlimen"], how="inner")

    assert len(df) == 222
    assert int(df["electors"].sum()) == 21_173_638
    bangi_n = int(df.loc[df["parlimen"] == "P.102 Bangi", "electors"].iloc[0])
    igan_n = int(df.loc[df["parlimen"] == "P.207 Igan", "electors"].iloc[0])
    assert bangi_n == 303_430
    assert igan_n == 28_290

    mean_electors = df["electors"].sum() / len(df)
    ratio = df["electors"].to_numpy() / mean_electors
    edges = [0.5, 2 / 3, 0.8, 1.25, 1.5, 2.0]
    df["color"] = [DIVERGE[i] for i in np.digitize(ratio, edges)]

    borneo_states = {"Sabah", "Sarawak", "W.P. Labuan"}
    kv_states = {"Selangor", "W.P. Kuala Lumpur", "W.P. Putrajaya"}
    pen_raw = df[~df["state"].isin(borneo_states)].copy()
    bor_raw = df[df["state"].isin(borneo_states)].copy()
    kv_raw = df[df["state"].isin(kv_states)].copy()

    tol = 2500.0 if compact else 2200.0
    pen = _drop_tiny_parts(_simplify(pen_raw, tol), 2_000_000.0)
    bor = _drop_tiny_parts(_simplify(bor_raw, tol), 2_000_000.0)
    kv = _drop_tiny_parts(_simplify(kv_raw, 600.0), 300_000.0)

    # The inset reaches 30 km east of Selangor so that "Bangi" sits on blank ground below its seat.
    b = kv_raw.total_bounds  # [-1019603, -151227, -892151, -8864]
    kv_xlim = (b[0] - 7_000.0, b[2] + 30_000.0)
    kv_ylim = (b[1] - 9_000.0, b[3] + 7_000.0)
    bangi_geom = kv_raw.loc[kv_raw["parlimen"] == "P.102 Bangi", "geometry"].iloc[0]
    bangi = bangi_geom.intersection(shapely.box(-1e7, -1e7, 1e7, -110_000.0)).representative_point()
    igan = _main_rep_point(bor_raw.loc[bor_raw["parlimen"] == "P.207 Igan", "geometry"].iloc[0])

    def draw(ax, parts):
        for gdf in parts:
            gdf.plot(ax=ax, color=gdf["color"], edgecolor="white", lw=0.35, zorder=2)
            _inner_borders(gdf, "state").plot(ax=ax, color="white", lw=1.2, zorder=3)

    def inset(iax):
        kv.plot(ax=iax, color=kv["color"], edgecolor="white", lw=0.45, zorder=2)
        _inner_borders(kv, "state").plot(ax=iax, color="white", lw=1.2, zorder=3)
        _clean_inset_frame(iax)
        iax.annotate("Klang Valley", (0, 1), xycoords="axes fraction", xytext=(0, 4),
                     textcoords="offset points", ha="left", va="bottom", fontsize=11, color=MUTED)
        _region(iax, (-994_000.0, -140_000.0), "Selangor")
        _leader_label(iax, (bangi.x, bangi.y), (-903_000.0, -140_000.0), "Bangi", ha="left")

    if not compact:
        w, h = 660, 368
        fig = plate(w, h)
        shift = -460_000.0  # Borneo moved west to close most of the sea gap, at the same scale
        bor = bor.assign(geometry=bor.geometry.translate(xoff=shift))
        ax = _map_axes(fig, 8, 68, 644, (-1_155_000.0, 575_000.0), (-355_000.0, 385_000.0))
        draw(ax, (pen, bor))
        iax = _map_axes(fig, 222, 182, 160, kv_xlim, kv_ylim)
        inset(iax)
        _source_box(ax, iax.get_xlim(), iax.get_ylim())
        _leader_label(ax, (igan.x + shift, igan.y), (105_000.0 + shift, -165_000.0), "Igan", ha="right")
        _region(ax, (575_000.0 + shift, -215_000.0), "Sarawak", ha="left")
        _region(ax, (640_000.0 + shift, 290_000.0), "Sabah")
        _draw_stepped_legend(fig, [130 / w, 26 / h, 400 / w, 8 / h], DIVERGE,
                             ["0.5", "0.67", "0.8", "1.25", "1.5", "2"],
                             title="Electors per seat relative to the national average")
    else:
        w, h = 350, 496
        fig = plate(w, h)
        s = 334.0 / 1_087_000.0  # px per metre, shared by the peninsula and Borneo
        pax = _map_axes(fig, 8, 294, round(550_000.0 * s), (-1_152_000.0, -602_000.0), (-305_000.0, 315_000.0))
        draw(pax, (pen,))
        iax = _map_axes(fig, 190, 312, 152, kv_xlim, kv_ylim)
        inset(iax)
        _source_box(pax, iax.get_xlim(), iax.get_ylim())
        bax = _map_axes(fig, 8, 62, 334, (-56_000.0, 1_031_000.0), (-355_000.0, 385_000.0))
        draw(bax, (bor,))
        _leader_label(bax, (igan.x, igan.y), (90_000.0, -40_000.0), "Igan", ha="right")
        _region(bax, (575_000.0, -215_000.0), "Sarawak", ha="left")
        _region(bax, (590_000.0, 300_000.0), "Sabah")
        _draw_stepped_legend(fig, [16 / w, 26 / h, 318 / w, 8 / h], DIVERGE,
                             ["0.5", "0.67", "0.8", "1.25", "1.5", "2"],
                             title="Electors per seat relative to the national average")
    return fig


def graph(compact: bool, draws):
    del draws
    g = load("Selangor")
    units_csv = pd.read_csv(INPUT / "units.csv").query("state == 'Selangor'").reset_index(drop=True)
    units_geo = gpd.read_file(INPUT / "units.geojson")
    sel = units_geo[units_geo["state"] == "Selangor"].sort_values("dun").reset_index(drop=True)

    assert len(g.pop) == 56
    assert len(g.edges) == 126
    assert len(sel) == 56
    assert sel["dun"].tolist() == units_csv["dun"].tolist()

    sel_laea = _simplify(sel.to_crs(LAEA), 180.0 if compact else 140.0)
    sel_laea["fill"] = np.where(g.rural > 0, LIGHT_GOLD, GRAPH_NEUTRAL)
    pts = np.array([[p.x, p.y] for p in (_main_rep_point(geom) for geom in sel_laea.geometry)])

    seats = gpd.read_file(INPUT / "seats.geojson").to_crs(LAEA)
    pj = seats[seats["state"] == "W.P. Putrajaya"].union_all().representative_point()

    xlim, ylim = (-1_023_000.0, -889_000.0), (-155_000.0, -5_000.0)
    if not compact:
        w, h = 660, 440
        fig = plate(w, h)
        ax = _map_axes(fig, 30, 8, 378, xlim, ylim)
        lw_edge, ms_dot = 0.8, 4.2
    else:
        w, h = 350, 446
        fig = plate(w, h)
        ax = _map_axes(fig, 8, 64, 334, xlim, ylim)
        lw_edge, ms_dot = 0.7, 3.4

    sel_laea.plot(ax=ax, color=sel_laea["fill"], edgecolor="white", lw=0.6, zorder=2)
    xs = np.column_stack([pts[g.edges[:, 0], 0], pts[g.edges[:, 1], 0], np.full(len(g.edges), np.nan)]).ravel()
    ys = np.column_stack([pts[g.edges[:, 0], 1], pts[g.edges[:, 1], 1], np.full(len(g.edges), np.nan)]).ravel()
    ax.plot(xs, ys, color=BLUE, lw=lw_edge, alpha=0.8, zorder=4)
    ax.plot(pts[:, 0], pts[:, 1], "o", ms=ms_dot, mfc=BLUE, mec="white", mew=0.5, zorder=5)

    # Hand-placed in the empty upper part of each hole, clear of the nodes on its rim.
    ax.text(-924_000.0, -83_600.0 if compact else -85_800.0, "Kuala\nLumpur", ha="center", va="center", fontsize=11, color=MUTED,
            linespacing=1.1, path_effects=_halo(), zorder=10)
    ax.annotate("Putrajaya", (pj.x, pj.y), xytext=(-919_500.0, -123_500.0), ha="left", va="top",
                fontsize=11, color=MUTED, path_effects=_halo(),
                arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.6, "shrinkA": 0, "shrinkB": 0},
                zorder=10)
    ax.plot(pj.x, pj.y, "o", ms=2, mfc=MUTED, mec="white", mew=0.6, zorder=11)

    handles = [
        Line2D([], [], ls="", marker="o", ms=ms_dot, mfc=BLUE, mec="white", mew=0.5),
        Line2D([], [], color=BLUE, lw=lw_edge),
        Patch(facecolor=LIGHT_GOLD, edgecolor="none"),
    ]
    labels = ["Assembly constituency", "Shares a boundary", "Below the state median density"]
    common = dict(handlelength=1.0, handleheight=8 / 12, handletextpad=0.5, borderaxespad=0,
                  borderpad=0, labelspacing=0.55, fontsize=12)
    if not compact:
        fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(432 / w, (8 + ax.bbox.height) / h),
                   ncols=1, **common)
    else:
        fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 8 / h), ncols=1, **common)
    return fig


def recount(compact: bool, draws):
    g = load("Selangor")
    _, ballots, _ = votes()
    units_geo = gpd.read_file(INPUT / "units.geojson")
    sel = units_geo[units_geo["state"] == "Selangor"].sort_values("dun").reset_index(drop=True)
    sel_laea = _simplify(sel.to_crs(LAEA), 600.0 if compact else 500.0)

    plans = draws["Selangor_25_maps"]
    base = abs(g.k * ordered(g.initial, g) - g.pop.sum()).sum()
    t = abs(g.k * ordered(plans, g) - g.pop.sum()).sum(axis=-1)
    keep = 1000 * abs(t - base) <= 2 * g.pop.sum() * g.k
    group = plans[keep]
    assert len(group) == 3044

    unit_leads_group, counts_group = _ph_unit_leads(group, ballots)
    recount_counts = analysis_recount(group)[0]
    assert np.array_equal(counts_group, recount_counts)
    assert int((counts_group > 16).sum()) == 3003
    assert int(np.median(counts_group)) == 19

    ge15_leads, ge15_counts = _ph_unit_leads(g.initial[None, :], ballots)
    assert int(ge15_counts[0]) == 16
    assert ge15_counts[0] == analysis_recount(g.initial[None, :])[0][0]

    idx19 = int(np.flatnonzero(counts_group == 19)[0])
    assert int(counts_group[idx19]) == 19

    share = unit_leads_group.mean(axis=0)
    share_cls = np.digitize(share, [0.2, 0.4, 0.6, 0.8], right=False)

    xlim, ylim = (-1_023_000.0, -889_000.0), (-155_000.0, -5_000.0)

    def panel(x0, y0, wpx, title, subtitle):
        ax = _map_axes(fig, x0, y0, wpx, xlim, ylim)
        top = y0 + ax.bbox.height
        # Every title sits on the same baseline, 23 px above the top of its panel.
        fig.text((x0 + wpx / 2) / w, (top + 23) / h, title, ha="center", va="baseline", fontsize=13, weight=500)
        fig.text((x0 + wpx / 2) / w, (top + 7) / h, subtitle, ha="center", va="baseline", fontsize=12, color=MUTED)
        return ax

    def seats_panel(ax, seat_assign, lead_mask):
        sel_laea.plot(ax=ax, color=np.where(lead_mask, PLUM, NEUTRAL), edgecolor="white", lw=0.35, zorder=2)
        _inner_borders(sel_laea.assign(seat=seat_assign), "seat").plot(ax=ax, color="white", lw=1.35, zorder=3)

    def share_panel(ax):
        sel_laea.plot(ax=ax, color=[PLUM_SEQ[i] for i in share_cls], edgecolor="white", lw=0.4, zorder=2)

    lead_handles = [Patch(facecolor=PLUM, edgecolor="none"), Patch(facecolor=NEUTRAL, edgecolor="none")]
    lead_legend = dict(ncols=2, handlelength=1.0, handleheight=8 / 12, handletextpad=0.5, columnspacing=1.5,
                       borderaxespad=0, borderpad=0, fontsize=12, loc="center")
    pct = [f"{v}%" for v in range(0, 101, 20)]

    if not compact:
        w, h = 660, 310
        fig = plate(w, h)
        pw, y0 = 202, 44
        xs = [12, 229, 446]
        seats_panel(panel(xs[0], y0, pw, "GE15", "PH leads in 16"), g.initial, ge15_leads[0])
        seats_panel(panel(xs[1], y0, pw, "A sampled map", "PH leads in 19"), group[idx19], unit_leads_group[idx19])
        share_panel(panel(xs[2], y0, pw, "How often PH leads", "Share of the matched maps"))
        fig.legend(lead_handles, ["PH lead", "Other"], bbox_to_anchor=((xs[0] + xs[1] + pw) / 2 / w, 30 / h),
                   **lead_legend)
        _draw_stepped_legend(fig, [(xs[2] + 10) / w, 26 / h, (pw - 20) / w, 8 / h], PLUM_SEQ, pct, outer_edges=True)
    else:
        w, h = 350, 586
        fig = plate(w, h)
        pw, y0 = 160, 364
        seats_panel(panel(10, y0, pw, "GE15", "PH leads in 16"), g.initial, ge15_leads[0])
        seats_panel(panel(180, y0, pw, "A sampled map", "PH leads in 19"), group[idx19], unit_leads_group[idx19])
        fig.legend(lead_handles, ["PH lead", "Other"], bbox_to_anchor=(0.5, (y0 - 16) / h), **lead_legend)
        share_panel(panel(65, 44, 220, "How often PH leads", "Share of the matched maps"))
        _draw_stepped_legend(fig, [75 / w, 26 / h, 200 / w, 8 / h], PLUM_SEQ, pct, outer_edges=True)

    return fig


def band(compact: bool, draws):
    g = load("Sarawak", bounded=False)
    seats_csv = pd.read_csv(INPUT / "seats.csv").query("state == 'Sarawak'").sort_values("electors").reset_index(drop=True)
    base = ordered(g.initial, g)
    assert np.array_equal(base, seats_csv["electors"].to_numpy())

    values = ordered(draws["Sarawak_25_free"], g)
    low, middle, high = np.quantile(values, [0.005, 0.5, 0.995], axis=(0, 1))

    below_ranks = np.flatnonzero(base < low) + 1
    above_ranks = np.flatnonzero(base > high) + 1
    assert np.array_equal(below_ranks, np.arange(11, 22))
    assert np.array_equal(above_ranks, np.arange(26, 32))

    igan_n = int(seats_csv.loc[seats_csv["parlimen"] == "P.207 Igan", "electors"].iloc[0])
    mas_n = int(seats_csv.loc[seats_csv["parlimen"] == "P.192 Mas Gading", "electors"].iloc[0])
    miri_n = int(seats_csv.loc[seats_csv["parlimen"] == "P.219 Miri", "electors"].iloc[0])
    assert igan_n == 28_290
    assert mas_n == 47_171
    assert miri_n == 143_229

    cls = np.where(base < low, "below", np.where(base > high, "above", "inside"))
    seats_csv["cls"] = cls

    seats_geo = gpd.read_file(INPUT / "seats.geojson")
    swk_geo = seats_geo[seats_geo["state"] == "Sarawak"].merge(seats_csv[["parlimen", "cls", "electors"]], on="parlimen")
    assert len(swk_geo) == 31
    swk_ll = swk_geo.to_crs(LAEA)
    swk_laea = _drop_tiny_parts(_simplify(swk_ll, 1750.0 if compact else 1500.0), 1_500_000.0)
    kch_xlim = (-12_000.0, 56_000.0)
    kch_ylim = (-295_000.0, -250_000.0)
    kch_box = shapely.box(kch_xlim[0], kch_ylim[0], kch_xlim[1], kch_ylim[1])
    kch_sub = swk_ll[swk_ll.intersects(kch_box)].copy()
    kch_laea = _drop_tiny_parts(_simplify(kch_sub, 250.0), 100_000.0)

    dot_palette = {"below": BLUE, "inside": MUTED, "above": GOLD}
    fill_palette = {"below": LIGHT_BLUE, "inside": NEUTRAL, "above": LIGHT_GOLD}
    swk_laea["fill"] = swk_laea["cls"].map(fill_palette)
    kch_laea["fill"] = kch_laea["cls"].map(fill_palette)

    ranks_x = np.arange(1, g.k + 1)

    def _pt(name: str, clip=None):
        geom = swk_ll.loc[swk_ll["parlimen"] == name, "geometry"].iloc[0]
        return _main_rep_point(geom if clip is None else geom.intersection(clip))

    # Targets on the visible part of each seat: Igan's coast, Mas Gading west of the Kuching box.
    igan_pt = _pt("P.207 Igan", shapely.box(-1e7, -145_000.0, 1e7, 1e7))
    mas_pt = _pt("P.192 Mas Gading", shapely.box(-1e7, -1e7, kch_xlim[0], 1e7))
    miri_pt = _pt("P.219 Miri")

    w, h = (350, 486) if compact else (660, 560)
    fig = plate(w, h)

    # Rank plot: heading at the top left, legend directly under it, as in figures.py.
    rows = 2 if compact else 1
    plot_top, plot_h, left = 30 + 18 * rows, (150 if compact else 180), 34
    ax = fig.add_axes([left / w, (h - plot_top - plot_h) / h, (w - left - 10) / w, plot_h / h])
    ax.fill_between(ranks_x, low / 1000, high / 1000, color=NEUTRAL, lw=0, zorder=1)
    ax.plot(ranks_x, middle / 1000, color=MUTED, lw=1.5, zorder=2)
    for c_key in ("inside", "below", "above"):
        mask = cls == c_key
        ax.plot(ranks_x[mask], base[mask] / 1000, "o", ms=5, color=dot_palette[c_key], mec="white", mew=0.45,
                zorder=4)
    ax.set(xlim=(0.4, 31.6), ylim=(0, 155), xticks=[1, 5, 10, 15, 20, 25, 31], yticks=[0, 50, 100, 150])
    ax.tick_params(labelsize=11, colors=MUTED)
    ax.set_xlabel("Rank by electorate, smallest to largest", fontsize=12, color=MUTED, labelpad=6)
    ax.grid(axis="y", color=RULE, lw=0.7)
    for sp in ax.spines.values():
        sp.set_visible(False)

    plot_leader = {"arrowstyle": "-", "color": MUTED, "lw": 0.6, "shrinkA": 1, "shrinkB": 3.5}
    ax.annotate("Igan", (1, base[0] / 1000), (2.0, 62), ha="left", va="bottom", fontsize=12, arrowprops=plot_leader)
    mas_idx = int(seats_csv.index[seats_csv["parlimen"] == "P.192 Mas Gading"][0])
    ax.annotate("Mas Gading", (mas_idx + 1, base[mas_idx] / 1000), (mas_idx + 1, 14), ha="center", va="top",
                fontsize=12, arrowprops=plot_leader)
    ax.annotate("Miri", (31, base[-1] / 1000), (28.6, base[-1] / 1000), ha="right", va="center", fontsize=12,
                arrowprops=plot_leader)

    renderer = fig.canvas.get_renderer()
    x_head = min(t.get_window_extent(renderer).x0 for t in ax.get_yticklabels())
    fig.text(x_head / w, 1 - 3 / h, "Registered electors per seat, thousands", va="top", fontsize=12)

    band_h = (Patch(facecolor=NEUTRAL, edgecolor="none"), Line2D([], [], color=MUTED, lw=1.5))
    cls_h = [
        (Patch(facecolor=fill_palette[c], edgecolor="none"),
         Line2D([], [], ls="", marker="o", ms=5, mfc=dot_palette[c], mec="white", mew=0.45))
        for c in ("below", "inside", "above")
    ]
    cls_l = ["Below the band", "Inside", "Above"]
    legend_kw = dict(loc="upper left", borderpad=0, borderaxespad=0, columnspacing=1.2, fontsize=12,
                     handlelength=28 / 12, handleheight=8 / 12, handletextpad=0.45,
                     handler_map={band_h: HandlerTuple(ndivide=1), tuple: HandlerTuple(ndivide=None, pad=4 / 12)})
    if compact:
        fig.legend([band_h], ["Middle 99% and median"], bbox_to_anchor=(x_head / w, 1 - 23 / h), **legend_kw)
        fig.legend(cls_h, cls_l, ncols=3, bbox_to_anchor=(x_head / w, 1 - 41 / h), **legend_kw)
    else:
        fig.legend([band_h, *cls_h], ["Middle 99% and median", *cls_l], ncols=4,
                   bbox_to_anchor=(x_head / w, 1 - 23 / h), **legend_kw)

    # Sarawak map, with Kuching enlarged in the sea to the north west.
    map_xlim, map_ylim = (-150_000.0, 640_000.0), (-356_000.0, 122_000.0)
    if not compact:
        mx = _map_axes(fig, 115, 10, 430, map_xlim, map_ylim)
        iax = _map_axes(fig, 119, 10 + mx.bbox.height - 98 - 16, 148, kch_xlim, kch_ylim)
    else:
        mx = _map_axes(fig, 8, 10, 334, map_xlim, map_ylim)
        iax = _map_axes(fig, 10, 10 + mx.bbox.height - 69 - 16, 104, kch_xlim, kch_ylim)

    swk_laea.plot(ax=mx, color=swk_laea["fill"], edgecolor="white", lw=0.45, zorder=2)
    _source_box(mx, iax.get_xlim(), iax.get_ylim())
    _leader_label(mx, (igan_pt.x, igan_pt.y), (195_000.0, -82_000.0), "Igan", va="bottom")
    mas_text = (-62_000.0, -171_000.0) if compact else (-56_000.0, mas_pt.y)
    _leader_label(mx, (mas_pt.x, mas_pt.y), mas_text, "Mas Gading", ha="center" if compact else "right")
    _leader_label(mx, (miri_pt.x, miri_pt.y), (420_000.0, 82_000.0), "Miri", ha="right", va="bottom")

    kch_laea.plot(ax=iax, color=kch_laea["fill"], edgecolor="white", lw=0.55, zorder=2)
    _clean_inset_frame(iax)
    iax.annotate("Kuching", (0, 1), xycoords="axes fraction", xytext=(0, 4), textcoords="offset points",
                 ha="left", va="bottom", fontsize=11, color=MUTED)
    return fig


def klang(compact: bool, draws):
    del draws
    duns = [
        "N.42 Meru",
        "N.43 Sementa",
        "N.44 Selat Klang",
        "N.45 Bandar Baru Klang",
        "N.46 Pelabuhan Klang",
        "N.47 Pandamaran",
    ]
    units_geo = gpd.read_file(INPUT / "units.geojson")
    d = (
        units_geo[(units_geo["state"] == "Selangor") & (units_geo["dun"].isin(duns))]
        .set_index("dun")
        .loc[duns]
        .reset_index()
        .to_crs(LAEA)
    )
    assert len(d) == 6
    d = _drop_tiny_parts(_simplify(d, 90.0), 50_000.0)

    _, by_unit, _ = votes()

    pts = {row["dun"]: _main_rep_point(row["geometry"]) for _, row in d.iterrows()}
    label_offsets = {
        "N.42 Meru": ("Meru", (0, 800)),
        "N.43 Sementa": ("Sementa", (600, -200)),
        "N.44 Selat Klang": ("Selat Klang", (-1200, 300)),
        "N.45 Bandar Baru Klang": ("Bandar Baru\nKlang", (300, 900)),
        "N.46 Pelabuhan Klang": ("Pelabuhan Klang", (1900, -1900)),
        "N.47 Pandamaran": ("Pandamaran", (1200, -1000)),
    }
    exchanged = {"N.44 Selat Klang", "N.45 Bandar Baru Klang"}

    b = d.total_bounds
    xlim = (b[0] - 1_000.0, b[2] + 1_000.0)
    ylim = (b[1] - 1_000.0, b[3] + 1_000.0)
    mw = 250
    mh = round((ylim[1] - ylim[0]) * mw / (xlim[1] - xlim[0]))
    # A block is the title, the map and the two lead bars; the figure ends 12 px below the last bar.
    bars_top = 26 + mh + 10
    block = bars_top + 46 + 6
    w, h = (350, 2 * block + 18) if compact else (660, block)
    fig = plate(w, h)

    for col, title in enumerate(("GE15", "After exchanging the two areas")):
        cx, top = (175.0, col * (block + 18)) if compact else (165.0 + 330.0 * col, 0.0)
        fig.text(cx / w, 1 - (top + 16) / h, title, ha="center", va="baseline", fontsize=13, weight=500)

        ax = _map_axes(fig, cx - mw / 2, h - top - 26 - mh, mw, xlim, ylim)
        d["seat"] = [0, 0, col, 1 - col, 1, 1]
        d.plot(ax=ax, color=[(LIGHT_BLUE, LIGHT_GOLD)[s] for s in d["seat"]], linewidth=0.6, edgecolor="white",
               zorder=2)
        d.dissolve("seat").boundary.plot(ax=ax, color=[BLUE, GOLD], linewidth=1.2, zorder=3)
        for dun in duns:
            text, (dx, dy) = label_offsets[dun]
            ax.text(pts[dun].x + dx, pts[dun].y + dy, text, ha="center", va="center", fontsize=12,
                    linespacing=1.05, color=INK if dun in exchanged else MUTED,
                    weight=500 if dun in exchanged else 400, path_effects=_halo(), zorder=5)

        # One bar per seat on a shared zero line: right for a PH lead, left for a PN lead.
        bax = fig.add_axes([(cx - 140) / w, (h - top - bars_top - 46) / h, 280 / w, 46 / h])
        bax.plot([0, 0], [-0.5, 1.5], color=MUTED, lw=0.8, zorder=2)
        for seat, sname in enumerate(("Kapar", "Klang")):
            group = d[d["seat"] == seat]["dun"]
            top2 = by_unit.loc[group].sum().nlargest(2)
            winner = str(top2.index[0])
            lead = int(top2.iloc[0] - top2.iloc[1])

            if col == 0 and sname == "Kapar":
                assert (winner, lead) == ("PN", 10_777)
            elif col == 0 and sname == "Klang":
                assert (winner, lead) == ("PH", 91_734)
            elif col == 1 and sname == "Kapar":
                assert (winner, lead) == ("PH", 47_221)
            elif col == 1 and sname == "Klang":
                assert (winner, lead) == ("PH", 33_736)

            y = 1 - seat
            signed = lead if winner == "PH" else -lead
            bax.barh(y, signed, height=0.5, color=(BLUE, GOLD)[seat], edgecolor="none", zorder=3)
            bax.text(-118_000, y, sname, va="center", ha="left", fontsize=12)
            side = 1 if signed >= 0 else -1
            bax.text(signed + side * 4_000, y, f"{winner} +{lead:,}", va="center",
                     ha="left" if side > 0 else "right", fontsize=12)

        bax.set_xlim(-120_000, 140_000)
        bax.set_ylim(-0.5, 1.5)
        bax.set_axis_off()

    return fig


MAPS = [
    ("nation", nation),
    ("graph", graph),
    ("recount", recount),
    ("band", band),
    ("klang", klang),
]
