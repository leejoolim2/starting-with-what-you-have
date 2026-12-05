# -*- coding: utf-8 -*-
"""
figstyle.py — shared plotting setup for every figure in the book.

Two jobs:
  1. Register a CJK-capable font so Korean labels render instead of tofu boxes.
     matplotlib's default (DejaVu Sans) has no Hangul glyphs.
  2. Provide a tiny bilingual label helper so the same script can emit the
     Korean edition and the English edition of each figure.

Font licensing (checked for commercial publication):
  Noto Sans / Serif CJK  — SIL Open Font License 1.1  (commercial use OK)
  DejaVu Sans            — Bitstream Vera License      (commercial use OK)
No proprietary or paid font is used anywhere in this book.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager


# --------------------------------------------------------------- font setup
def _pick_cjk_font():
    """Return the name of an installed pan-CJK font, or None."""
    wanted = ["Noto Sans CJK KR", "Noto Sans CJK JP", "Noto Sans CJK SC",
              "Noto Sans KR", "NanumGothic", "Malgun Gothic", "AppleGothic"]
    have = {f.name for f in font_manager.fontManager.ttflist}
    for w in wanted:
        if w in have:
            return w
    # Noto CJK ships as .ttc collections that fontconfig knows but matplotlib
    # may not have scanned; register them explicitly.
    import glob
    for path in glob.glob("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc") + \
                glob.glob("/usr/share/fonts/**/NotoSansCJK*.ttc", recursive=True):
        try:
            font_manager.fontManager.addfont(path)
        except Exception:
            continue
    have = {f.name for f in font_manager.fontManager.ttflist}
    for w in wanted:
        if w in have:
            return w
    return None


CJK_FONT = _pick_cjk_font()


def use(lang="ko"):
    """Apply the house style. lang='ko' selects a Hangul-capable font."""
    plt.rcdefaults()
    plt.rcParams.update({
        "figure.dpi": 125,
        "savefig.dpi": 125,
        "axes.grid": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 11.5,
        "axes.titlesize": 13.0,
        "axes.labelsize": 12.0,
        "legend.fontsize": 10.5,
        "xtick.labelsize": 10.5,
        "ytick.labelsize": 10.5,
        "figure.titlesize": 14.0,
        "axes.unicode_minus": False,   # keep the minus sign from becoming tofu
    })
    if lang == "ko" and CJK_FONT:
        plt.rcParams["font.family"] = CJK_FONT
    else:
        plt.rcParams["font.family"] = "DejaVu Sans"
    return plt


# ------------------------------------------------------------ label helper
class L:
    """Bilingual label bundle:  L(ko='밀도', en='Density')[lang]"""

    def __init__(self, ko, en):
        self.ko, self.en = ko, en

    def __getitem__(self, lang):
        return self.ko if lang == "ko" else self.en


def T(lang, ko, en):
    """Inline shorthand for a single bilingual string."""
    return ko if lang == "ko" else en


def check_glyphs(lang="ko"):
    """Sanity check that the selected font can actually draw Hangul."""
    if lang != "ko":
        return True
    if not CJK_FONT:
        return False
    from matplotlib.font_manager import findfont, FontProperties
    from fontTools.ttLib import TTFont, TTCollection
    path = findfont(FontProperties(family=CJK_FONT))
    try:
        f = TTCollection(path).fonts[0] if path.endswith(".ttc") else TTFont(path)
        cmap = f.getBestCmap()
        probe = "\uB370\uC774\uD130"  # Hangul probe: does the font carry CJK glyphs?
        return all(ord(c) in cmap for c in probe)
    except Exception:
        return None  # unknown, but a CJK font was found


# ============================================================== print mode
# Added for the revised printing (December 2026, DESIGN_GUIDE D9). use() and
# the notebook cells are unchanged; only the make_figure_N_1.py scripts call
# print_mode(). Figures are drawn at their printed size (4.6 in wide), so
# every text object is >= 8 pt on the page.
PRINT_WIDTH_IN = 4.6
PRINT_DPI = 400
MIN_TEXT_PT = 8.0


def print_mode():
    """House style at printed size: ticks/legend 8 pt, titles and axis labels 8.5 pt."""
    use("en")
    plt.rcParams.update({
        "figure.dpi": 100,
        "savefig.dpi": PRINT_DPI,
        "savefig.facecolor": "white",
        "font.size": 8.0,
        "axes.titlesize": 8.5,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 8.0,
        "legend.title_fontsize": 8.0,
        "figure.titlesize": 8.5,
        "axes.titlelocation": "left",
        "axes.titlepad": 3.0,
        "axes.labelpad": 2.0,
        "lines.linewidth": 0.75,
        "axes.linewidth": 0.75,
        "patch.linewidth": 0.75,
        "hatch.linewidth": 0.5,
        "xtick.major.width": 0.75,
        "ytick.major.width": 0.75,
        "xtick.minor.width": 0.5,
        "ytick.minor.width": 0.5,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.major.pad": 1.5,
        "ytick.major.pad": 1.5,
        "legend.frameon": False,
        "legend.handlelength": 1.4,
        "legend.borderaxespad": 0.3,
        "mathtext.fontset": "custom",
        "mathtext.rm": "DejaVu Sans",
        "mathtext.bf": "DejaVu Sans:bold",
    })
    return plt


def panel_title(ax, label, *lines, **kw):
    """'(a) Title' with the panel label in bold, left-aligned."""
    text = r"$\mathbf{(%s)}$ " % label + "\n".join(lines)
    return ax.set_title(text, loc="left", **kw)


def text_sizes(fig, min_pt=MIN_TEXT_PT):
    """Font size of every visible text object; raises if any is below min_pt."""
    import matplotlib.text as mtext
    fig.canvas.draw()
    hidden = set()                      # axis texts of axes drawn with axis off
    for a in fig.axes:
        if not a.axison:
            for axis in (a.xaxis, a.yaxis):
                hidden.update(id(x) for x in axis.findobj(mtext.Text))
    rows = []
    for t in fig.findobj(mtext.Text):
        s = t.get_text()
        if t.get_visible() and s and s.strip() and id(t) not in hidden:
            rows.append((float(t.get_fontsize()), s.replace("\n", " ")[:60]))
    small = [r for r in rows if r[0] < min_pt - 1e-9]
    if small:
        raise AssertionError(f"text below {min_pt} pt: {small}")
    return {"n_text": len(rows), "min_pt": min(r[0] for r in rows),
            "max_pt": max(r[0] for r in rows),
            "sizes": sorted({r[0] for r in rows})}


import os


class BookValues:
    """Numbers printed in the book, checked against the re-run analysis."""

    def __init__(self):
        self.rows = []

    def check(self, label, got, book, ndigits=None):
        g = float(got)
        if ndigits is None:
            ok = g == float(book)
        else:
            ok = round(g, ndigits) == round(float(book), ndigits)
        self.rows.append({"label": label, "got": g, "book": float(book),
                          "ndigits": ndigits, "ok": bool(ok)})
        if not ok and os.environ.get("FIGSTYLE_COLLECT") != "1":
            raise AssertionError(f"{label}: re-run {g!r} != book {book!r} "
                                 f"(at {ndigits} decimals)")
        return g


def save_print(fig, png_path, book_jpg=None, report=None, book_values=None,
               min_pt=MIN_TEXT_PT):
    """Check sizes, then save the repository PNG and (optionally) the book JPEG."""
    import json
    w, h = fig.get_size_inches()
    bad = [r for r in (book_values.rows if book_values else []) if not r["ok"]]
    draft_dir = os.environ.get("FIGSTYLE_DRAFT_DIR")
    if bad and not draft_dir:
        raise AssertionError(f"book values not reproduced, figure not saved: {bad}")
    if draft_dir:                       # review copy only; never the repository/book files
        png_path = os.path.join(draft_dir, os.path.basename(png_path))
        book_jpg = None
    if abs(w - PRINT_WIDTH_IN) > 1e-6:
        raise AssertionError(f"figure width {w} in != {PRINT_WIDTH_IN} in")
    sizes = text_sizes(fig, min_pt)
    os.makedirs(os.path.dirname(os.path.abspath(png_path)), exist_ok=True)
    fig.savefig(png_path, dpi=PRINT_DPI)
    if book_jpg:
        from PIL import Image
        Image.open(png_path).convert("RGB").save(book_jpg, "JPEG", quality=95,
                                                 dpi=(PRINT_DPI, PRINT_DPI))
    info = {"png": os.path.basename(png_path), "width_in": round(w, 3),
            "height_in": round(h, 3), "dpi": PRINT_DPI, "text": sizes,
            "book_values": book_values.rows if book_values else []}
    if report:
        with open(report, "w", encoding="utf-8") as f:
            json.dump(info, f, ensure_ascii=False, indent=1)
    return info


def cli_args():
    """--book-image PATH (also write the book JPEG) and --report PATH (JSON)."""
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--book-image")
    ap.add_argument("--report")
    return ap.parse_args()
