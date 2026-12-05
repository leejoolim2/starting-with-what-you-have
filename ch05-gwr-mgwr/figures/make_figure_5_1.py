# -*- coding: utf-8 -*-
"""
make_figure_5_1.py — Figure 5-1 at printed size (revised printing, December 2026).

Caption: (a) GWR local coefficient for distance to the centre (SD 0.363),
(b) GWR road-access coefficient, almost uniform (SD 0.124), same colour scale,
(c) MGWR bandwidths 56 / 45 / 151 / 164.

Reads only this chapter's module and data. Writes figures/figure_5_1.png and,
with --book-image PATH, the book's JPEG. BOOK_VALUES are the numbers printed in
the book; the script stops (AssertionError) if the re-run differs.

    python figures/make_figure_5_1.py [--book-image PATH] [--report PATH]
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
import gwr_pipeline as gp

BOOK_VALUES = {"gwr_bw": 66, "gwr_R2": 0.694, "gwr_AICc": 590.5, "r_truth": 0.906,
               "sd_dist": 0.363, "sd_road": 0.124,
               "mgwr_bw": {"Intercept": 56, "Distance to centre": 45,
                           "Road access": 151, "Flood risk": 164},
               "mgwr_AICc": 582.0, "mgwr_R2": 0.681}
X_COLS = ["dist_cbd", "road_access", "flood_risk"]
gdf = gp.load("data/phnompenh_parcels.geojson", "land_price", X_COLS)
y, X, coords = gp.prepare(gdf, "land_price", X_COLS)
g, bw = gp.run_gwr(y, X, coords)
m, bws = gp.run_mgwr(y, X, coords)
B = g.params
bv.check("GWR bandwidth", bw, BOOK_VALUES["gwr_bw"])
bv.check("GWR R2", g.R2, BOOK_VALUES["gwr_R2"], 3)
bv.check("GWR AICc", g.aicc, BOOK_VALUES["gwr_AICc"], 1)
bv.check("GWR vs planted r", np.corrcoef(B[:, 1], gdf.true_b_dist)[0, 1], BOOK_VALUES["r_truth"], 3)
sd_dist = bv.check("SD of distance coefficient", B[:, 1].std(), BOOK_VALUES["sd_dist"], 3)
sd_road = bv.check("SD of road-access coefficient", B[:, 2].std(), BOOK_VALUES["sd_road"], 3)
for (name, book), b in zip(BOOK_VALUES["mgwr_bw"].items(), bws):
    bv.check(f"MGWR bandwidth, {name}", b, book)
bv.check("MGWR AICc", m.aicc, BOOK_VALUES["mgwr_AICc"], 1)
bv.check("MGWR R2", m.R2, BOOK_VALUES["mgwr_R2"], 3)

W, H = fs.PRINT_WIDTH_IN, 3.75
fig = plt.figure(figsize=(W, H))
S = 1.9                                   # map side (in)
GAP = W - 2 * S
MY = 1.50                                 # map bottom (in)
axa = fig.add_axes([0, MY / H, S / W, S / H])
axb = fig.add_axes([(S + GAP) / W, MY / H, S / W, S / H])
cax = fig.add_axes([0.9 / W, (MY - 0.17) / H, (W - 1.8) / W, 0.07 / H])
axc = fig.add_axes([1.25 / W, 0.31 / H, (W - 1.45) / W, 0.55 / H])

x, yy = gdf.geometry.centroid.x.values, gdf.geometry.centroid.y.values
lim = float(np.abs(B[:, 1:3]).max())
lim = np.ceil(lim * 10) / 10
norm = plt.Normalize(-lim, lim)                       # one scale for (a) and (b)
for ax, j in [(axa, 1), (axb, 2)]:
    ax.scatter(x, yy, c=B[:, j], cmap="RdBu_r", norm=norm, s=6, linewidths=0)
    if B[:, j].min() < 0 < B[:, j].max():             # sign boundary for greyscale
        ax.tricontour(x, yy, B[:, j], levels=[0], colors="black", linewidths=0.75,
                      linestyles="--")
    ax.set_aspect("equal")
    ax.margins(0.03)                                  # keep edge points inside the panel
    ax.set_axis_off()
fs.panel_title(axa, "a", "Local coefficient:", f"distance to centre, SD {sd_dist:.3f}")
fs.panel_title(axb, "b", "Local coefficient:", f"road access, SD {sd_road:.3f}")
cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap="RdBu_r"), cax=cax,
                  orientation="horizontal")
cb.set_label("GWR local coefficient (standardised; dashed line = 0)")
cb.ax.axvline(0, color="black", lw=0.75, ls="--")

names = list(BOOK_VALUES["mgwr_bw"])
vals = [float(b) for b in bws]
ypos = np.arange(len(names))[::-1]
axc.barh(ypos, vals, color="#7f7f7f", height=0.62)
for yp, v in zip(ypos, vals):
    axc.text(v + 3, yp, f"{v:.0f}", va="center", ha="left")
axc.set_yticks(ypos, names)
axc.set_xlim(0, 300)
axc.set_xlabel("MGWR bandwidth (nearest neighbours, of 300)")
axc.spines[["top", "right"]].set_visible(False)
tc = fs.panel_title(axc, "c", "MGWR bandwidths")
tc.set_x(-1.25 / (W - 1.45))                          # align with (a) at the figure edge

out = os.path.join(HERE, "figure_5_1.png")
info = fs.save_print(fig, out, args.book_image, args.report, bv)
print(info["text"])
