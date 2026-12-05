# -*- coding: utf-8 -*-
"""
make_figure_7_1.py — Figure 7-1 at printed size (revised printing, December 2026).

Caption: (a) NDVI, (b) NDBI, (c) land surface temperature, (d) and (e) the
2015 and 2023 classifications, (f) newly urbanised areas. Indices and LST are
the 2023 scene; classes are the six of Section 7.4 (same classifier at both dates).

Reads only this chapter's module and data. Writes figures/figure_7_1.png and,
with --book-image PATH, the book's JPEG. BOOK_VALUES are the numbers printed in
the book; the script stops (AssertionError) if the re-run differs.

    python figures/make_figure_7_1.py [--book-image PATH] [--report PATH]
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

import rasterio
from matplotlib.colors import ListedColormap, to_rgb
from matplotlib.patches import Patch
import rs_toolkit as rs

NAMES = ["Water", "Forest", "Farmland", "Formal", "Informal", "Bare"]
BOOK_VALUES = {
    "ndvi_mean": (0.544, 0.512), "ndbi_mean": (-0.133, -0.116), "lst_mean": (30.06, 31.70),
    "oa": 0.997, "kappa": 0.997, "oa_2023": 0.983, "ndvi_lst_r": -0.454,
    "transition": [[1413, 0, 0, 0, 0, 0], [0, 5193, 0, 0, 0, 0], [0, 0, 25858, 1707, 811, 0],
                   [0, 0, 0, 2779, 422, 0], [0, 0, 0, 8, 836, 0], [0, 0, 0, 0, 0, 973]],
    "net_ha_formal": 116.4, "net_ha_informal": 110.2,
}
s15, _ = rs.read_scene("data/scene_2015.tif")
s23, _ = rs.read_scene("data/scene_2023.tif")
with rasterio.open("data/landcover_truth.tif") as src:
    truth = src.read()
for i, (yr, s) in enumerate([(2015, s15), (2023, s23)]):
    bv.check(f"NDVI mean {yr}", np.nanmean(rs.ndvi(s)), BOOK_VALUES["ndvi_mean"][i], 3)
    bv.check(f"NDBI mean {yr}", np.nanmean(rs.ndbi(s)), BOOK_VALUES["ndbi_mean"][i], 3)
    bv.check(f"LST mean {yr}", np.nanmean(s["lst_c"]), BOOK_VALUES["lst_mean"][i], 2)
lc15, metrics, clf = rs.classify(s15, truth[0])
lc23 = clf.predict(rs.build_features(s23)).reshape(truth[1].shape)
bv.check("overall accuracy", metrics["overall_accuracy"], BOOK_VALUES["oa"], 3)
bv.check("kappa", metrics["kappa"], BOOK_VALUES["kappa"], 3)
bv.check("2023 accuracy", (truth[1].ravel() == lc23.ravel()).mean(), BOOK_VALUES["oa_2023"], 3)
bv.check("NDVI-LST r (2023)", np.corrcoef(rs.ndvi(s23).ravel(), s23["lst_c"].ravel())[0, 1],
         BOOK_VALUES["ndvi_lst_r"], 3)
cm = rs.change_matrix(lc15, lc23, NAMES).values
for i in range(6):
    for j in range(6):
        bv.check(f"transition {NAMES[i]}->{NAMES[j]}", cm[i, j], BOOK_VALUES["transition"][i][j])
PX_HA = 30 * 30 / 10000
bv.check("net gain formal (ha)", ((lc23 == 3).sum() - (lc15 == 3).sum()) * PX_HA, BOOK_VALUES["net_ha_formal"], 1)
bv.check("net gain informal (ha)", ((lc23 == 4).sum() - (lc15 == 4).sum()) * PX_HA, BOOK_VALUES["net_ha_informal"], 1)
URBAN = [3, 4]
new_urban = (~np.isin(lc15, URBAN)) & np.isin(lc23, URBAN)
bv.check("newly urbanised pixels (farmland->formal + farmland->informal)", new_urban.sum(),
         BOOK_VALUES["transition"][2][3] + BOOK_VALUES["transition"][2][4])

# six classes separated by lightness (CIE L*), not by hue alone
COLS = {"Water": "#3182bd", "Forest": "#00441b", "Farmland": "#edf8b1",
        "Formal": "#969696", "Informal": "#a50f15", "Bare": "#e3c7a1"}
def lstar(hexcol):
    c = np.array(to_rgb(hexcol))
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    Y = c @ [0.2126, 0.7152, 0.0722]
    return 116 * (Y ** (1 / 3) if Y > 0.008856 else 7.787 * Y + 16 / 116) - 16
L = sorted(lstar(COLS[n]) for n in NAMES)
assert min(np.diff(L)) >= 9, ("classes too close in lightness", L)
cmap_lc = ListedColormap([COLS[n] for n in NAMES])

W, H = fs.PRINT_WIDTH_IN, 3.7
fig = plt.figure(figsize=(W, H))
S = 1.25
GAP = (W - 3 * S) / 2
def axes_at(col, bottom):
    return fig.add_axes([col * (S + GAP) / W, bottom / H, S / W, S / H])
top = [axes_at(i, 2.13) for i in range(3)]
bot = [axes_at(i, 0.29) for i in range(3)]
caxes = [fig.add_axes([(i * (S + GAP) + 0.06) / W, 2.02 / H, (S - 0.12) / W, 0.06 / H]) for i in range(3)]

layers = [(rs.ndvi(s23), "YlGn", "a", ["NDVI — vegetation"], None),
          (rs.ndbi(s23), "pink_r", "b", ["NDBI — built-up"], None),
          (s23["lst_c"], "inferno", "c", ["Land surface", "temperature, °C"], None)]
for ax, cax, (arr, cmap, lab, title, unit) in zip(top, caxes, layers):
    lo, hi = np.nanpercentile(arr, [1, 99])
    im = ax.imshow(arr, cmap=cmap, vmin=lo, vmax=hi, interpolation="nearest")
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.locator = plt.MaxNLocator(3)
    cb.update_ticks()
    if unit:
        cb.set_label(unit, labelpad=1)
    fs.panel_title(ax, lab, *title)

for ax, arr, lab, title in [(bot[0], lc15, "d", ["2015 land cover"]),
                            (bot[1], lc23, "e", ["2023 land cover"])]:
    ax.imshow(arr, cmap=cmap_lc, vmin=-0.5, vmax=5.5, interpolation="nearest")
    fs.panel_title(ax, lab, *title)
bot[2].imshow(np.where(new_urban, 0.0, 1.0), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
fs.panel_title(bot[2], "f", "Newly urbanised", "2015 to 2023")
for ax in top + bot:
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_linewidth(0.5); sp.set_color("#555555")
handles = [Patch(facecolor=COLS[n], edgecolor="#555555", linewidth=0.4, label=n) for n in NAMES]
fig.legend(handles=handles, loc="lower center", ncol=6, bbox_to_anchor=(0.5, 0.0),
           columnspacing=0.7, handlelength=1.0, handletextpad=0.3, borderaxespad=0.1)

out = os.path.join(HERE, "figure_7_1.png")
info = fs.save_print(fig, out, args.book_image, args.report, bv)
print(info["text"], [round(x, 1) for x in L])
