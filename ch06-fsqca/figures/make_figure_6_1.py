# -*- coding: utf-8 -*-
"""
make_figure_6_1.py — Figure 6-1 at printed size (revised printing, December 2026).

Caption: (a) calibration curve and the three anchors, (b) necessity XY plot
(points below the diagonal), (c) sufficiency XY plot (points above it).
(b) uses the condition with the highest necessity consistency in the book's
Step 3 table (participation); (c) the first path of the complex solution
(finance . capacity).

Reads only this chapter's module and data. Writes figures/figure_6_1.png and,
with --book-image PATH, the book's JPEG. BOOK_VALUES are the numbers printed in
the book; the script stops (AssertionError) if the re-run differs.

    python figures/make_figure_6_1.py [--book-image PATH] [--report PATH]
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
import fsqca

BOOK_VALUES = {"anchors": {"full_out": 2, "crossover": 5, "full_in": 8},
               "necessity": {"participation": (0.808, 0.727), "tenure": (0.790, 0.762),
                             "finance": (0.758, 0.766), "capacity": (0.665, 0.613)},
               "path_finance_capacity": (0.932, 0.552), "n_cases": 32}
CONDS = ["tenure", "finance", "participation", "capacity"]
df = pd.read_csv("data/upgrading_cities.csv")
A = BOOK_VALUES["anchors"]
cond = {c: fsqca.calibrate(df[c], A["full_in"], A["crossover"], A["full_out"]) for c in CONDS}
Y = np.asarray(fsqca.calibrate(df["upgrade_success"], A["full_in"], A["crossover"], A["full_out"]), float)
bv.check("cases", len(df), BOOK_VALUES["n_cases"])
nec = {}
for c, (bcons, bcov) in BOOK_VALUES["necessity"].items():
    X = np.asarray(cond[c], float)
    nec[c] = (bv.check(f"necessity consistency, {c}", fsqca.nec_consistency(X, Y), bcons, 3),
              bv.check(f"necessity coverage, {c}", fsqca.nec_coverage(X, Y), bcov, 3))
top = max(nec, key=lambda c: nec[c][0])
assert top == "participation", top
# complex solution, first path: finance . capacity
tt = fsqca.truth_table(cond, Y, freq_cutoff=1, cons_cutoff=0.80)
sol = fsqca.express(fsqca.minimise(tt, CONDS), CONDS)
assert any(set(s.replace(" ", "").split("*")) == {"finance", "capacity"} for s in sol), sol
P = np.minimum(np.asarray(cond["finance"], float), np.asarray(cond["capacity"], float))
p_cons = bv.check("finance.capacity consistency", fsqca.consistency(P, Y), BOOK_VALUES["path_finance_capacity"][0], 3)
p_cov = bv.check("finance.capacity raw coverage", fsqca.coverage(P, Y), BOOK_VALUES["path_finance_capacity"][1], 3)
anc = {k: float(fsqca.calibrate(np.array([v], float), A["full_in"], A["crossover"], A["full_out"])[0])
       for k, v in A.items()}
bv.check("membership at full_out", anc["full_out"], 0.05, 3)
bv.check("membership at crossover", anc["crossover"], 0.5, 3)
bv.check("membership at full_in", anc["full_in"], 0.95, 3)

W, H = fs.PRINT_WIDTH_IN, 3.6
fig = plt.figure(figsize=(W, H))
axa = fig.add_axes([0.55 / W, 2.50 / H, (W - 0.75) / W, 0.80 / H])
S = 1.45
axb = fig.add_axes([0.55 / W, 0.36 / H, S / W, S / H])
axc = fig.add_axes([(W - 0.32 - S) / W, 0.36 / H, S / W, S / H])

raw = np.linspace(0, 10, 300)
axa.plot(raw, fsqca.calibrate(raw, A["full_in"], A["crossover"], A["full_out"]), color="black", lw=1.0)
for k in ["full_out", "crossover", "full_in"]:
    axa.axvline(A[k], color="#8a8a8a", ls="--", lw=0.75)
    axa.plot([A[k]], [anc[k]], "o", ms=3.5, color="black")
    up = k == "full_out"                               # keep clear of the x axis
    axa.annotate(f"{k} = {A[k]}", (A[k], anc[k]), xytext=(-4, 4) if up else (4, -3),
                 textcoords="offset points", ha="right" if up else "left",
                 va="bottom" if up else "top")
axa.set_xlim(0, 10); axa.set_ylim(-0.03, 1.03)
axa.set_yticks([0, 0.5, 1])
axa.set_xlabel("Raw value (0 to 10)", labelpad=1)
axa.set_ylabel("Membership")
fs.panel_title(axa, "a", "Calibration: raw value to membership").set_x(-0.55 / (W - 0.75))

def xy(ax, x, title, xlabel):
    ax.plot([0, 1], [0, 1], color="#8a8a8a", ls="--", lw=0.75)
    ax.scatter(x, Y, s=9, color="black", linewidths=0)
    ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02)
    ax.set_xticks([0, 0.5, 1]); ax.set_yticks([0, 0.5, 1])
    ax.set_aspect("equal")
    ax.set_xlabel(xlabel, labelpad=1)
    return title

xy(axb, np.asarray(cond[top], float), None, f"Membership in {top}")
axb.set_ylabel("Outcome membership")
fs.panel_title(axb, "b", "Necessity XY plot", f"consistency {nec[top][0]:.3f}")
axb._left_title.set_x(-0.55 / S)
xy(axc, P, None, "Membership in finance · capacity")
fs.panel_title(axc, "c", "Sufficiency XY plot", f"consistency {p_cons:.3f}")
axc._left_title.set_x(-0.40 / S)

out = os.path.join(HERE, "figure_6_1.png")
info = fs.save_print(fig, out, args.book_image, args.report, bv)
print(info["text"])
