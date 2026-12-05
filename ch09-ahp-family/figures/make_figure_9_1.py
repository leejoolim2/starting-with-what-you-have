# -*- coding: utf-8 -*-
"""
make_figure_9_1.py — Figure 9-1 at printed size (revised printing, December 2026).

Caption: (a) AHP and fuzzy AHP weights, error bars = fuzzy intervals,
(b) respondent CRs and who was screened out, (c) weights before and after
screening, (d) IPA quadrant plot. Uses mcdm_toolkit functions only.

Reads only this chapter's module and data. Writes figures/figure_9_1.png and,
with --book-image PATH, the book's JPEG. BOOK_VALUES are the numbers printed in
the book; the script stops (AssertionError) if the re-run differs.

    python figures/make_figure_9_1.py [--book-image PATH] [--report PATH]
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
import mcdm_toolkit as m

LABELS = ["water", "sanitation", "roads", "electricity", "tenure"]
SHOW = {"water": "Water", "sanitation": "Sanitation", "roads": "Roads",
        "electricity": "Power", "tenure": "Tenure"}
BOOK_VALUES = {
    "n_pass": 20, "n_fail": 5, "failing_CR": [0.238, 0.447, 1.128, 1.501, 1.581],
    "w_screened": {"tenure": 0.4386, "water": 0.2461, "sanitation": 0.1546, "roads": 0.1011, "electricity": 0.0596},
    "w_all": {"tenure": 0.3847, "water": 0.2489, "sanitation": 0.1680, "roads": 0.1245, "electricity": 0.0739},
    "group_CR": 0.0006, "fuzzy_crisp": {"tenure": 0.4300, "water": 0.2473},
    "fuzzy_tenure": (0.249, 0.443, 0.744), "top_cut_pp": 5.4,
    "performance": {"tenure": 1.81, "water": 3.10, "sanitation": 2.62, "roads": 3.24, "electricity": 3.71},
    "quadrant": {"tenure": "Concentrate here", "water": "Keep up the good work", "sanitation": "Low priority",
                 "roads": "Possible overkill", "electricity": "Possible overkill"},
}
mats = np.load("data/matrices.npy")
scr = m.screen_respondents(mats, cr_max=0.10)
bv.check("respondents passing", int(scr.keep.sum()), BOOK_VALUES["n_pass"])
bv.check("respondents failing", int((~scr.keep).sum()), BOOK_VALUES["n_fail"])
for got, book in zip(sorted(scr.CR[~scr.keep]), BOOK_VALUES["failing_CR"]):
    bv.check("failing CR", got, book, 3)
G = m.aggregate_judgments(mats[scr.keep.values])
res = m.ahp(G, LABELS)
w_keep = res["weights"]
w_all = m.ahp(m.aggregate_judgments(mats), LABELS)["weights"]
bv.check("group CR", res["CR"], BOOK_VALUES["group_CR"], 4)
for k in LABELS:
    bv.check(f"weight screened, {k}", w_keep[k], BOOK_VALUES["w_screened"][k], 4)
    bv.check(f"weight unscreened, {k}", w_all[k], BOOK_VALUES["w_all"][k], 4)
cut = bv.check("top item cut (pp)", (w_keep["tenure"] - w_all["tenure"]) * 100, BOOK_VALUES["top_cut_pp"], 1)
fz = m.fuzzy_ahp(G, LABELS)
for k, book in BOOK_VALUES["fuzzy_crisp"].items():
    bv.check(f"fuzzy defuzzified, {k}", fz["weights"][k], book, 4)
for got, book in zip(fz["fuzzy_weights"]["tenure"], BOOK_VALUES["fuzzy_tenure"]):
    bv.check("fuzzy interval, tenure", got, book, 3)
perf = pd.read_csv("data/performance_survey.csv")[LABELS].mean().values
imp = np.array([w_keep[k] for k in LABELS])
ipa, (imp_mean, perf_mean) = m.ipa(imp, perf, LABELS)
for k, p, qd in zip(LABELS, perf, ipa.quadrant):
    bv.check(f"performance, {k}", p, BOOK_VALUES["performance"][k], 2)
    assert qd == BOOK_VALUES["quadrant"][k], (k, qd)

W = fs.PRINT_WIDTH_IN
H = W * 1369 / 1838
fig = plt.figure(figsize=(W, H))
LM, AW, AH = 0.50, W / 2 - 0.58, 1.0
def panel(col, bottom, ah=AH):
    return fig.add_axes([(col * W / 2 + LM) / W, bottom / H, AW / W, ah / H])
a, b = panel(0, 2.13, 0.92), panel(1, 2.13, 0.92)
c, d = panel(0, 0.52, 0.84), panel(1, 0.52, 0.84)
def title(ax, *args):
    fs.panel_title(ax, *args).set_x(-LM / AW)
DARK, LIGHT = "#2166ac", "#c8c8c8"
order = ["tenure", "water", "sanitation", "roads", "electricity"]       # by weight
x = np.arange(len(order))
wb = 0.38

# (a) AHP vs fuzzy AHP, fuzzy interval as error bar
ahp_w = np.array([w_keep[k] for k in order])
fz_w = np.array([fz["weights"][k] for k in order])
lo = np.array([fz["fuzzy_weights"][k][0] for k in order])
hi = np.array([fz["fuzzy_weights"][k][2] for k in order])
a.bar(x - wb / 2, ahp_w, wb, color=DARK, edgecolor="#333333", linewidth=0.5, label="AHP")
a.bar(x + wb / 2, fz_w, wb, color=LIGHT, edgecolor="#333333", linewidth=0.5, hatch="///", label="Fuzzy AHP")
a.errorbar(x + wb / 2, fz_w, yerr=[fz_w - lo, hi - fz_w], fmt="none", ecolor="black",
           elinewidth=0.75, capsize=1.5, capthick=0.75)
a.set_xticks(x, [SHOW[k] for k in order], rotation=30, ha="right", rotation_mode="anchor")
a.set_ylabel("Weight"); a.set_ylim(0, 0.8); a.set_yticks([0, 0.2, 0.4, 0.6])
a.legend(loc="upper right", labelspacing=0.2)
title(a, "a", "AHP vs fuzzy AHP weights", "Error bars: fuzzy intervals")

# (b) consistency screening
crs = np.sort(scr.CR.values)
keep = crs < 0.10
b.bar(np.arange(len(crs))[keep], crs[keep], color=LIGHT, edgecolor="#333333", linewidth=0.4, width=0.8)
b.bar(np.arange(len(crs))[~keep], crs[~keep], color="#a50f15", edgecolor="#333333", linewidth=0.4,
      width=0.8, hatch="///")
b.axhline(0.10, color="black", ls="--", lw=0.75)
b.set_yscale("log")
b.set_xlabel("Respondent (sorted by CR)"); b.set_ylabel("Consistency\nratio")
b.set_xticks([0, 5, 10, 15, 20, 24])
title(b, "b", "Consistency screening —", f"{int(keep.sum())} pass / {int((~keep).sum())} fail")

# (c) before / after screening
xs = np.arange(len(LABELS))
c.bar(xs - wb / 2, [w_keep[k] for k in LABELS], wb, color=DARK, edgecolor="#333333", linewidth=0.5, label="After screening")
c.bar(xs + wb / 2, [w_all[k] for k in LABELS], wb, color=LIGHT, edgecolor="#333333", linewidth=0.5, label="Before screening")
c.set_xticks(xs, [SHOW[k] for k in LABELS], rotation=30, ha="right", rotation_mode="anchor")
c.set_ylabel("Weight"); c.set_ylim(0, 0.62); c.set_yticks([0, 0.2, 0.4])
c.legend(loc="upper left", labelspacing=0.2)
title(c, "c", "Skipping screening cuts the", f"top item by {cut:.1f}pp")

# (d) IPA
d.scatter(perf, imp, s=14, color="black", zorder=3)
d.axvline(perf_mean, color="#8a8a8a", ls="--", lw=0.75)
d.axhline(imp_mean, color="#8a8a8a", ls="--", lw=0.75)
for k, p, i in zip(LABELS, perf, imp):
    left = k in ("sanitation", "electricity")      # keep clear of the cross-hair, Water and Roads
    off = (-4, 0) if k == "electricity" else ((-3, -3) if left else (3, 3))
    d.annotate(SHOW[k], (p, i), xytext=off, textcoords="offset points", ha="right" if left else "left",
               va="center" if k == "electricity" else ("top" if left else "bottom"))
d.set_xlim(1.5, 4.3); d.set_ylim(0, 0.52)
d.set_xlabel("Current performance"); d.set_ylabel("Importance")
title(d, "d", "Importance-Performance Analysis", "Top-left = concentrate here")

out = os.path.join(HERE, "figure_9_1.png")
info = fs.save_print(fig, out, args.book_image, args.report, bv)
print(info["text"], round(H, 4))
