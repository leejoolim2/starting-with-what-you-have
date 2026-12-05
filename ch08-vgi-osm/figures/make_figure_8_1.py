# -*- coding: utf-8 -*-
"""
make_figure_8_1.py — Figure 8-1 at printed size (revised printing, December 2026).

Same four panels as before: (a) completeness by settlement type, (b) observed
vs actual buildings (the ranking inverts), (c) contributors vs completeness,
(d) orientation entropy. Aspect ratio kept from the previous file (1844 x 1369).

Reads only this chapter's module and data. Writes figures/figure_8_1.png and,
with --book-image PATH, the book's JPEG. BOOK_VALUES are the numbers printed in
the book; the script stops (AssertionError) if the re-run differs.

    python figures/make_figure_8_1.py [--book-image PATH] [--report PATH]
"""
import os, sys, warnings
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
CH = os.path.dirname(HERE)
ROOT = os.path.dirname(CH)
sys.path.insert(0, CH)
sys.path.insert(0, os.path.join(ROOT, "shared"))
import numpy as np
import figstyle as fs

args = fs.cli_args()
plt = fs.print_mode()
os.chdir(CH)
bv = fs.BookValues()

import pandas as pd
import geopandas as gpd
import vgi_toolkit as v

BOOK_VALUES = {"completeness": [0.949, 0.698, 0.349], "osm": [486, 125, 222],
               "actual": [512, 180, 635], "r_contrib": 0.959, "entropy": [0.193, 0.193, 0.730],
               "street_density": [14.00, 8.00, 2.61]}
TYPES = ["Central", "Formal periphery", "Informal"]           # zone_type 0, 1, 2
bld = gpd.read_file("data/osm_buildings.geojson")
roads = gpd.read_file("data/osm_roads.geojson")
zones = gpd.read_file("data/zones.geojson")
truth = pd.read_csv("data/ground_truth.csv")
obs = bld.groupby("zone_id").size().rename("n_osm")
comp = truth.set_index("zone_id").join(obs).fillna(0)
comp["completeness"] = comp.n_osm / comp.buildings_true
by = comp.groupby("zone_type")
c_mean = by.completeness.mean().reindex([0, 1, 2]).values
osm_mean = by.n_osm.mean().reindex([0, 1, 2]).values
act_mean = by.buildings_true.mean().reindex([0, 1, 2]).values
for i, t in enumerate(TYPES):
    bv.check(f"completeness, {t}", c_mean[i], BOOK_VALUES["completeness"][i], 3)
    bv.check(f"OSM buildings, {t}", osm_mean[i], BOOK_VALUES["osm"][i], 0)
    bv.check(f"actual buildings, {t}", act_mean[i], BOOK_VALUES["actual"][i], 0)
contrib = bld.groupby("zone_id").n_contributors.mean().reindex(comp.index)
r = bv.check("contributors vs completeness r", np.corrcoef(contrib, comp.completeness)[0, 1],
             BOOK_VALUES["r_contrib"], 3)
net = v.network_metrics(roads, zones).merge(truth[["zone_id", "zone_type"]], on="zone_id")
ent = net.groupby("zone_type").orientation_entropy.mean().reindex([0, 1, 2]).values
dens = net.groupby("zone_type").street_km_per_km2.mean().reindex([0, 1, 2]).values
for i, t in enumerate(TYPES):
    bv.check(f"orientation entropy, {t}", ent[i], BOOK_VALUES["entropy"][i], 3)
    bv.check(f"street density, {t}", dens[i], BOOK_VALUES["street_density"][i], 2)
assert list(np.argsort(-osm_mean)) == [0, 2, 1] and list(np.argsort(-act_mean)) == [2, 0, 1]

# three zone types: lightness steps + hatching on one, markers in (c)
COL = ["#2166ac", "#92c5de", "#d6604d"]
HATCH = [None, None, "////"]
MARK = ["o", "s", "^"]

W = fs.PRINT_WIDTH_IN
H = W * 1369 / 1844
fig = plt.figure(figsize=(W, H))
LM, AH = [0.50, 0.68], 1.0                      # y-label room per column, axes height (in)
AW = [W / 2 - lm - 0.05 for lm in LM]
def panel(col, bottom, ah=AH):
    ax = fig.add_axes([(col * W / 2 + LM[col]) / W, bottom / H, AW[col] / W, ah / H])
    ax._col = col
    return ax
a, b = panel(0, 2.03), panel(1, 2.03)
c, d = panel(0, 0.33, 0.93), panel(1, 0.33, 0.93)
def title(ax, *args):
    fs.panel_title(ax, *args).set_x(-LM[ax._col] / AW[ax._col])   # titles start at the column edge
XT = ["Central", "Formal\nperiphery", "Informal"]
x = np.arange(3)

a.bar(x, c_mean, color=COL, hatch=HATCH, edgecolor="#333333", linewidth=0.5, width=0.62)
a.axhline(1.0, color="#8a8a8a", ls=":", lw=0.75)
for i, val in enumerate(c_mean):
    a.text(i, val + 0.03, f"{val:.0%}", ha="center", va="bottom",
           bbox=dict(facecolor="white", edgecolor="none", pad=0.6))
a.set_ylim(0, 1.2); a.set_yticks([0, 0.5, 1.0])
a.set_xticks(x, XT); a.set_ylabel("OSM\ncompleteness")
title(a, "a", "Completeness by settlement type", "Informal areas are mapped least")

wbar = 0.38
b.bar(x - wbar / 2, osm_mean, wbar, color="#cccccc", edgecolor="#333333", linewidth=0.5, label="OSM observed")
b.bar(x + wbar / 2, act_mean, wbar, color="#333333", edgecolor="#333333", linewidth=0.5, label="True density")
b.set_xticks(x, XT); b.set_ylabel("Mean\nbuildings\nper zone")
b.set_ylim(0, 900); b.set_yticks([0, 300, 600])
b.legend(loc="upper left", bbox_to_anchor=(0.0, 1.04), labelspacing=0.2)
# previous second line "The densest area looks the sparsest" dropped (D9 check): in this data the
# informal zone appears middling, not sparsest (book Step 6: "appears merely middling").
title(b, "b", "Uncorrected, the ranking inverts")

for i, t in enumerate(TYPES):
    m = (comp.zone_type == i).values
    c.scatter(contrib[m], comp.completeness[m], s=14, marker=MARK[i], color=COL[i],
              edgecolor="#333333", linewidth=0.4, label=t, zorder=3)
k, q = np.polyfit(contrib, comp.completeness, 1)
xx = np.array([contrib.min(), contrib.max()])
c.plot(xx, k * xx + q, color="#555555", ls="--", lw=0.75)
c.set_xlabel("Contributors per zone"); c.set_ylabel("Completeness")
c.set_ylim(0, 1.05); c.set_yticks([0, 0.5, 1.0]); c.set_xticks([2, 4, 6, 8, 10])
c.legend(loc="lower right", handletextpad=0.2, borderaxespad=0.1, labelspacing=0.2)
c.text(0.03, 0.97, f"r = {r:.3f}", transform=c.transAxes, ha="left", va="top")
# previous second title line "correlation with contributor count r = 0.959" does not fit
# at 8.5 pt; the computed r is kept as an in-panel label (D9-3).
title(c, "c", "Estimating completeness from", "an intrinsic proxy")

d.bar(x, ent, color=COL, hatch=HATCH, edgecolor="#333333", linewidth=0.5, width=0.62)
for i, val in enumerate(ent):
    d.text(i, val + 0.02, f"{val:.3f}", ha="center", va="bottom")
d.set_ylim(0, 1.0); d.set_yticks([0, 0.5])
d.set_xticks(x, XT); d.set_ylabel("Street\norientation\nentropy")
title(d, "d", "Planned vs self-built fabric", "One number separates the two")

for ax in (a, b, d):
    ax.tick_params(axis="x", length=0)

out = os.path.join(HERE, "figure_8_1.png")
info = fs.save_print(fig, out, args.book_image, args.report, bv)
print(info["text"], round(H, 4))
