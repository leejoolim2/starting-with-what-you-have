# -*- coding: utf-8 -*-
"""
make_figure_11_1.py — Figure 11-1 at printed size (revised printing, December 2026).

Same four panels: (a) learning curves by language, (b) topics against true
categories, (c) GVI distribution by street type, (d) GVI alone vs the full
feature set. Aspect ratio kept (1931 x 1481). The street-view images are read
from data/streetview.zip (extracted to a temporary folder, not into the repo).

Reads only this chapter's module and data. Writes figures/figure_11_1.png and,
with --book-image PATH, the book's JPEG. BOOK_VALUES are the numbers printed in
the book; the script stops (AssertionError) if the re-run differs.

    python figures/make_figure_11_1.py [--book-image PATH] [--report PATH]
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

import tempfile, zipfile
import pandas as pd
import text_toolkit as tt
import image_toolkit as it

BOOK_VALUES = {
    "lc_en": {50: 0.761, 100: 0.863, 200: 0.900, 400: 0.912, 800: 0.916, 1600: 0.922},
    "lc_lr": {50: 0.612, 100: 0.640, 200: 0.724, 400: 0.803, 800: 0.817, 1600: 0.814},
    "agreement": 0.929, "f1_en": 0.919, "f1_lr": 0.827,
    "gvi": {"green": (0.277, 0.167, 0.397), "formal": (0.147, 0.064, 0.230), "informal": (0.084, 0.027, 0.147)},
    "gvi_r": 1.0000, "f1_gvi": 0.696, "f1_all": 0.900, "gain": 0.204,
}
en = pd.read_csv("data/complaints_en.csv")
lr = pd.read_csv("data/complaints_lowres.csv")
ce = tt.learning_curve(en.text.values, en.label.values)
cl = tt.learning_curve(lr.text.values, lr.label.values)
for n in BOOK_VALUES["lc_en"]:
    bv.check(f"learning curve EN n={n}", ce.set_index("n_train").f1_macro[n], BOOK_VALUES["lc_en"][n], 3)
    bv.check(f"learning curve low-res n={n}", cl.set_index("n_train").f1_macro[n], BOOK_VALUES["lc_lr"][n], 3)
_, Wt, _ = tt.topic_model(en.text.values, n_topics=5)
ct = tt.topic_label_crosstab(Wt, en.label.values)
agree = bv.check("topic-label agreement", ct.values.max(axis=1).sum() / ct.values.sum(), BOOK_VALUES["agreement"], 3)

LABELS_CSV = os.path.abspath("data/streetview_labels.csv")
here = os.getcwd()
if not os.path.isdir("data/streetview"):
    tmp = tempfile.mkdtemp(prefix="sv_")
    with zipfile.ZipFile("data/streetview.zip") as z:
        z.extractall(os.path.join(tmp, "data", "streetview"))
    os.chdir(tmp)
X, y, dfi = it.build_feature_table(LABELS_CSV)
os.chdir(here)
gi = it.FEATURE_NAMES.index("GVI")
dfi["GVI"] = X[:, gi]
bv.check("GVI vs planted green r", np.corrcoef(dfi.true_green, dfi.GVI)[0, 1], BOOK_VALUES["gvi_r"], 4)
for lab, (mean, lo, hi) in BOOK_VALUES["gvi"].items():
    g = dfi.GVI[dfi.label == lab]
    bv.check(f"GVI mean {lab}", g.mean(), mean, 3)
    bv.check(f"GVI min {lab}", g.min(), lo, 3)
    bv.check(f"GVI max {lab}", g.max(), hi, 3)
f_g = bv.check("F1 GVI alone", it.evaluate(X[:, [gi]], y)["f1_macro_mean"], BOOK_VALUES["f1_gvi"], 3)
f_a = bv.check("F1 all features", it.evaluate(X, y)["f1_macro_mean"], BOOK_VALUES["f1_all"], 3)
bv.check("gain", f_a - f_g, BOOK_VALUES["gain"], 3)

W = fs.PRINT_WIDTH_IN
H = W * 1481 / 1931
fig = plt.figure(figsize=(W, H))
def panel(col, bottom, ah, lm, aw=None):
    aw = (W / 2 - lm - 0.06) if aw is None else aw
    ax = fig.add_axes([(col * W / 2 + lm) / W, bottom / H, aw / W, ah / H])
    ax._lm, ax._aw = lm, aw
    return ax
def title(ax, *args):
    fs.panel_title(ax, *args).set_x(-ax._lm / ax._aw)
a = panel(0, 2.12, 0.80, 0.50)
b = panel(1, 2.12, 0.80, 0.62)
c = panel(0, 0.40, 0.86, 0.50)
d = panel(1, 0.40, 0.86, 0.50)

# (a) learning curves: marker + line style differ, not only colour
a.fill_between(ce.n_train, cl.f1_macro, ce.f1_macro, color="#eeeeee", lw=0)
a.plot(ce.n_train, ce.f1_macro, "-o", color="#2166ac", ms=3, label="English (high-resource)")
a.plot(cl.n_train, cl.f1_macro, "--s", color="#b2182b", ms=3, label="Low-resource language")
a.set_xscale("log")
a.set_xticks(list(ce.n_train), [str(n) for n in ce.n_train]); a.minorticks_off()
a.set_ylim(0.30, 1.0); a.set_yticks([0.4, 0.6, 0.8])
a.set_xlabel("Labelled documents"); a.set_ylabel("F1 (macro)")
a.legend(loc="lower right", labelspacing=0.2, handlelength=2.0)
title(a, "a", "How many labels are needed?", "English saturates at 200;", "low-resource needs twice")

# (b) topics vs categories
M = ct.values
b.imshow(M, cmap="Greys", vmin=0, vmax=M.max() * 1.4, aspect="auto")
for i in range(M.shape[0]):
    for k in range(M.shape[1]):
        b.text(k, i, str(M[i, k]), ha="center", va="center",
               color="white" if M[i, k] > M.max() * 0.7 else "black")
b.set_xticks(range(M.shape[1]), list(ct.columns), rotation=30, ha="right", rotation_mode="anchor")
b.set_yticks(range(M.shape[0]), [f"Topic {i}" for i in ct.index])
b.tick_params(length=0)
for sp in b.spines.values():
    sp.set_visible(False)
title(b, "b", "Unsupervised topics vs true", "categories", f"{agree:.1%} agreement with no hand labels")

# (c) GVI by street type: three fills told apart by hatch and edge, not colour alone
bins = np.linspace(0.02, 0.40, 39)
for lab, name, fc, hatch in [("informal", "Informal", "#d6604d", "////"),
                             ("formal", "Formal", "#bdbdbd", None),
                             ("green", "Green", "#1b7837", None)]:
    c.hist(dfi.GVI[dfi.label == lab], bins=bins, histtype="stepfilled", alpha=0.55 if lab == "green" else 0.8,
           facecolor=fc, edgecolor="#333333", linewidth=0.4, hatch=hatch, label=name)
c.set_xlabel("Green View Index"); c.set_ylabel("Number of\nimages")
c.set_xticks([0.1, 0.2, 0.3, 0.4])
c.set_ylim(0, 19)
c.legend(loc="upper right", labelspacing=0.2, borderaxespad=0.0, frameon=True,
         facecolor="white", edgecolor="none", framealpha=1.0)
title(c, "c", "Green View Index from street imagery", "Distributions overlap; one index", "is not enough")

# (d) one index vs all features
vals = [f_g, f_a]
d.bar([0, 1], vals, color=["#bdbdbd", "#2166ac"], edgecolor="#333333", linewidth=0.5, width=0.55)
for i, v in enumerate(vals):
    d.text(i, v + 0.02, f"{v:.3f}", ha="center", va="bottom")
d.set_xticks([0, 1], ["GVI alone", "Colour +\ntexture + GVI"])
d.set_xlim(-0.55, 1.6)
d.tick_params(axis="x", length=0)
d.set_ylim(0, 1.05); d.set_yticks([0, 0.5, 1.0]); d.set_ylabel("F1 (macro)")
title(d, "d", "One index is not enough", f"Adding texture gains +{f_a - f_g:.3f}")

out = os.path.join(HERE, "figure_11_1.png")
info = fs.save_print(fig, out, args.book_image, args.report, bv)
print(info["text"], round(H, 4))
