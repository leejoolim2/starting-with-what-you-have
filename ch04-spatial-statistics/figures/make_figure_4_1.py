# -*- coding: utf-8 -*-
"""
make_figure_4_1.py — Figure 4-1 at printed size (revised printing, December 2026).

(a) raw informal-housing rate, (b) LISA clusters (FDR), (c) Gi* z-scores, side by side.

Reads only this chapter's module and data. Writes figures/figure_4_1.png and,
with --book-image PATH, the book's JPEG. BOOK_VALUES are the numbers printed in
the book; the script stops (AssertionError) if the re-run differs.

    python figures/make_figure_4_1.py [--book-image PATH] [--report PATH]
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

import geopandas as gpd
from matplotlib.patches import Patch
import spatial_hotspots as sh

BOOK_VALUES = {"moran_I": 0.706, "HH_fdr": 18, "LL_fdr": 9, "HL_fdr": 2,
               "HH_raw": 23, "LL_raw": 28, "HL_raw": 4, "gi_hot95": 6, "n_units": 144}

COL = "informal_rate"
gdf = sh.load_and_check("data/phnompenh_communes.geojson", COL)
w = sh.build_weights(gdf, "queen")
mi = sh.global_moran(gdf, COL, w)
gdf = sh.lisa(gdf, COL, w)
gdf = sh.getis_gi_star(gdf, COL, w)

from esda.moran import Moran_Local
lm = Moran_Local(gdf[COL], w, permutations=999, seed=42)
raw = lm.p_sim < 0.05
bv.check("units", len(gdf), BOOK_VALUES["n_units"])
bv.check("Global Moran's I", mi.I, BOOK_VALUES["moran_I"], 3)
bv.check("High-High, uncorrected", int((raw & (lm.q == 1)).sum()), BOOK_VALUES["HH_raw"])
bv.check("Low-Low, uncorrected", int((raw & (lm.q == 3)).sum()), BOOK_VALUES["LL_raw"])
bv.check("High-Low, uncorrected", int((raw & (lm.q == 4)).sum()), BOOK_VALUES["HL_raw"])
bv.check("High-High, FDR", int((gdf.lisa_label == "High-High").sum()), BOOK_VALUES["HH_fdr"])
bv.check("Low-Low, FDR", int((gdf.lisa_label == "Low-Low").sum()), BOOK_VALUES["LL_fdr"])
bv.check("High-Low, FDR", int((gdf.lisa_label == "High-Low").sum()), BOOK_VALUES["HL_fdr"])
bv.check("Gi* hotspots z > 1.96", int((gdf.gi_z > 1.96).sum()), BOOK_VALUES["gi_hot95"])

W, H = fs.PRINT_WIDTH_IN, 2.3
fig = plt.figure(figsize=(W, H))
S, GAP, Y0 = 1.45, (W - 3 * 1.45) / 2, 0.46          # map size, gap, map bottom (in)
ax = [fig.add_axes([(i * (S + GAP)) / W, Y0 / H, S / W, S / H]) for i in range(3)]
cax = [fig.add_axes([0.08 / W, 0.33 / H, (S - 0.16) / W, 0.07 / H]), None,
       fig.add_axes([(2 * (S + GAP) + 0.08) / W, 0.33 / H, (S - 0.16) / W, 0.07 / H])]
EDGE = dict(edgecolor="white", linewidth=0.3)
NEG_HATCH = dict(facecolor="none", hatch="///", edgecolor="#7a7a7a", linewidth=0)

# (a) raw rate: sequential, lightness monotone
gdf.plot(column=COL, cmap="OrRd", ax=ax[0], **EDGE)
sm_a = plt.cm.ScalarMappable(cmap="OrRd", norm=plt.Normalize(gdf[COL].min(), gdf[COL].max()))
cb = fig.colorbar(sm_a, cax=cax[0], orientation="horizontal")
cb.set_label("Informal housing rate")
cb.set_ticks([0.1, 0.3, 0.5])

# (b) LISA: lightness steps + hatching, never colour alone
LISA = [("High-High", "#a50f15", None), ("Low-Low", "#4f8fc6", "///"),
        ("High-Low", "#fdae61", None), ("Low-High", "#c6dbef", "..."),
        ("ns", "#ececec", None)]
handles = []
for name, col, hatch in LISA:
    sub = gdf[gdf.lisa_label == name]
    if len(sub):
        sub.plot(ax=ax[1], color=col, hatch=hatch, edgecolor="white", linewidth=0.3)
    handles.append(Patch(facecolor=col, hatch=hatch, edgecolor="#555555", linewidth=0.4,
                         label="n.s." if name == "ns" else name))
fig.legend(handles=handles, loc="upper center", ncol=2,
           bbox_to_anchor=((S + GAP + S / 2) / W, (Y0 - 0.03) / H),
           columnspacing=0.8, handlelength=1.2, handleheight=0.9, handletextpad=0.3,
           labelspacing=0.25, borderaxespad=0.0, borderpad=0.0)

# (c) Gi*: diverging; negative side hatched (map and colour bar) so the sign survives greyscale
gdf.plot(column="gi_z", cmap="RdBu_r", vmin=-3, vmax=3, ax=ax[2], **EDGE)
gdf[gdf.gi_z < 0].plot(ax=ax[2], **NEG_HATCH)
sm_c = plt.cm.ScalarMappable(cmap="RdBu_r", norm=plt.Normalize(-3, 3))
cb = fig.colorbar(sm_c, cax=cax[2], orientation="horizontal")
cb.set_label("Gi* z-score")
cb.set_ticks([-3, -2, -1, 0, 1, 2, 3])
cax[2].add_patch(plt.Rectangle((-3, 0), 3, 1, transform=cax[2].transData, **NEG_HATCH))

fs.panel_title(ax[0], "a", "Raw data: informal", "housing rate")
fs.panel_title(ax[1], "b", "LISA: local cluster", "types")
fs.panel_title(ax[2], "c", "Getis-Ord Gi*:", "hotspot intensity")
for a in ax:
    a.set_axis_off()
    a.set_aspect("equal")

out = os.path.join(HERE, "figure_4_1.png")
info = fs.save_print(fig, out, args.book_image, args.report, bv)
print(info["text"])
