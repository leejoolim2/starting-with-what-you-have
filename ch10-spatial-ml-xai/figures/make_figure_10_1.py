# -*- coding: utf-8 -*-
"""
make_figure_10_1.py — Figure 10-1 at printed size (revised printing, December 2026).

Same four panels: (a) R2 under random vs spatial-block CV, (b) NDVI partial
dependence and the recovered threshold, (c) local SHAP for building density,
(d) SHAP feature importance. Aspect ratio kept (1930 x 1481).

Reads only this chapter's module and data. Writes figures/figure_10_1.png and,
with --book-image PATH, the book's JPEG. BOOK_VALUES are the numbers printed in
the book; the script stops (AssertionError) if the re-run differs.

    python figures/make_figure_10_1.py [--book-image PATH] [--report PATH]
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
import spatial_ml as sm

FEATS = ["ndvi", "bld_density", "dist_water_m", "impervious", "elevation_m"]
NICE = {"ndvi": "NDVI", "bld_density": "Building density",
        "dist_water_m": "Dist. to water", "impervious": "Impervious",
        "elevation_m": "Elevation (noise)"}
BOOK_VALUES = {"cv": {"OLS": (0.726, 0.476, 0.250), "RandomForest": (0.931, 0.834, 0.097),
                      "XGBoost": (0.924, 0.837, 0.087)},
               "threshold": 0.450,
               "shap": {"bld_density": 1.312, "ndvi": 0.620, "dist_water_m": 0.428,
                        "impervious": 0.129, "elevation_m": 0.031},
               "shap_core": 2.715, "shap_periphery": -1.257, "shap_r": 0.981,
               "pd": {0.10: 26.43, 0.30: 24.96, 0.45: 22.75, 0.60: 22.76, 0.80: 22.78}}
df = pd.read_csv("data/urban_heat.csv")
X, y, co = df[FEATS].values, df.lst_c.values, df[["x", "y"]].values
models = sm.fit_models(X, y)
cv = {}
for name, (br, bs, bo) in BOOK_VALUES["cv"].items():
    r = sm.random_cv(models[name], X, y)["r2_mean"]
    s = sm.spatial_block_cv(models[name], X, y, co)["r2_mean"]
    cv[name] = (bv.check(f"{name} random CV", r, br, 3), bv.check(f"{name} spatial CV", s, bs, 3))
    bv.check(f"{name} overstatement", r - s, bo, 3)
rf = models["RandomForest"]
xs, pdv = sm.partial_dependence(rf, X, 0)
slope = np.gradient(pdv, xs)
thr = bv.check("recovered NDVI threshold", xs[np.argmax(slope < slope.min() * 0.25)] if False else
               xs[np.argmax(slope > slope.min() * 0.25)], BOOK_VALUES["threshold"], 2)
for v, book in BOOK_VALUES["pd"].items():
    bv.check(f"PD at NDVI {v:.2f}", pdv[int(np.argmin(abs(xs - v)))], book, 2)
sv, imp = sm.shap_values(rf, X, FEATS)
mabs = dict(zip(imp.feature, imp.mean_abs_shap))
for k, book in BOOK_VALUES["shap"].items():
    bv.check(f"mean |SHAP|, {k}", mabs[k], book, 3)
j = FEATS.index("bld_density")
d_core = np.hypot(co[:, 0] - 6000, co[:, 1] - 6000)
bv.check("local SHAP core", sv[d_core < 3000, j].mean(), BOOK_VALUES["shap_core"], 3)
bv.check("local SHAP periphery", sv[d_core > 6000, j].mean(), BOOK_VALUES["shap_periphery"], 3)
w_core = np.exp(-(d_core ** 2) / (2 * 3000 ** 2))
bv.check("local SHAP vs planted r", np.corrcoef(sv[:, j], w_core * df.bld_density.values)[0, 1],
         BOOK_VALUES["shap_r"], 3)

W = fs.PRINT_WIDTH_IN
H = W * 1481 / 1930
fig = plt.figure(figsize=(W, H))
LM = [0.50, 0.50]
def panel(col, bottom, ah, lm=None, aw=None):
    lm = LM[col] if lm is None else lm
    aw = (W / 2 - lm - 0.06) if aw is None else aw
    ax = fig.add_axes([(col * W / 2 + lm) / W, bottom / H, aw / W, ah / H])
    ax._lm, ax._aw = lm, aw
    return ax
def title(ax, *args):
    fs.panel_title(ax, *args).set_x(-ax._lm / ax._aw)
a = panel(0, 2.24, 0.86)
b = panel(1, 2.24, 0.86)
c = panel(0, 0.34, 1.08, lm=0.42, aw=1.08)
cax = fig.add_axes([(0.42 + 1.08 + 0.05) / W, 0.34 / H, 0.06 / W, 1.08 / H])
dd = panel(1, 0.34, 1.08, lm=0.78)

# (a) validation schemes; light vs dark so the pair survives greyscale
names = list(BOOK_VALUES["cv"])
x = np.arange(len(names)); wb = 0.38
rr = [cv[n][0] for n in names]; ss = [cv[n][1] for n in names]
a.bar(x - wb / 2, rr, wb, color="#f4a582", edgecolor="#333333", linewidth=0.5, hatch="///", label="Random k-fold CV")
a.bar(x + wb / 2, ss, wb, color="#2166ac", edgecolor="#333333", linewidth=0.5, label="Spatial block CV")
for i, n in enumerate(names):
    a.text(i, max(rr[i], ss[i]) + 0.03, f"+{rr[i] - ss[i]:.3f}", ha="center", va="bottom")
a.set_xticks(x, ["OLS", "Random\nforest", "XGBoost"]); a.set_ylim(0, 1.9); a.set_yticks([0, 0.5, 1.0])
a.set_ylabel("R²")
a.legend(loc="upper left", ncol=1, labelspacing=0.15, borderaxespad=0.1, handlelength=1.2)
a.tick_params(axis="x", length=0)
title(a, "a", "Validation choice inflates skill", "Random CV leaks across space")

# (b) partial dependence
b.plot(xs, pdv, color="black", lw=1.0)
b.axvline(thr, color="#555555", ls="--", lw=0.75)
b.text(thr + 0.03, pdv.max(), f"Planted {thr:.2f},\nrecovered", ha="left", va="top")
b.set_xlabel("NDVI"); b.set_ylabel("Predicted\nLST (°C)")
b.set_xticks([0.2, 0.4, 0.6, 0.8])
title(b, "b", "Partial dependence, NDVI", f"Cooling stops above {thr:.2f}")

# (c) local SHAP map; diverging, sign boundary drawn
lim = float(np.abs(sv[:, j]).max())
norm = plt.Normalize(-lim, lim)
c.scatter(co[:, 0] / 1000, co[:, 1] / 1000, c=sv[:, j], cmap="RdBu_r", norm=norm, s=2.5, linewidths=0)
c.tricontour(co[:, 0] / 1000, co[:, 1] / 1000, sv[:, j], levels=[0], colors="black",
             linewidths=0.75, linestyles="--")
c.set_aspect("equal")
c.set_xlabel("Easting (km)"); c.set_ylabel("Northing (km)")
c.set_xticks([0, 6, 12]); c.set_yticks([0, 6]); c.set_ylim(0, 12)
cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap="RdBu_r"), cax=cax)
cb.set_label("SHAP (°C)", labelpad=1)
cb.set_ticks([-4, 0, 4])
cb.ax.axhline(0, color="black", ls="--", lw=0.75)
title(c, "c", "Local SHAP, building density", "Warms the core only")

# (d) importance
order = list(imp.feature)[::-1]
vals = [mabs[k] for k in order]
cols = ["#bdbdbd" if k == "elevation_m" else "#2166ac" for k in order]
dd.barh(np.arange(len(order)), vals, color=cols, edgecolor="#333333", linewidth=0.5, height=0.65)
dd.set_yticks(np.arange(len(order)), [NICE[k] for k in order])
dd.set_xlabel("Mean |SHAP| (°C)")
dd.set_xticks([0, 0.5, 1.0])
title(dd, "d", "SHAP feature importance", "Planted noise variable near zero")

out = os.path.join(HERE, "figure_10_1.png")
info = fs.save_print(fig, out, args.book_image, args.report, bv)
print(info["text"], round(H, 4))
