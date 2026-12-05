# Starting With What You Have

Code and data for *Starting With What You Have: Quantitative and Spatial Methods for Urban Research in the Global South* by Joolim Lee, PhD.

Twelve methods, and the data conditions each one actually needs. Every method in Part 2 of the book is runnable here, on synthetic data with a known answer planted in it, so you can confirm the method works before trusting it on your own material.

## Quick start

No installation, in a browser:

1. Open any notebook under `chNN-*/notebooks/` in [Google Colab](https://colab.research.google.com/).
2. Run all cells.

Locally:

```bash
git clone https://github.com/leejoolim2/starting-with-what-you-have.git
cd starting-with-what-you-have
pip install -r requirements.txt
python ch04-spatial-statistics/spatial_hotspots.py
```

## What is here

| Directory | Chapter | Method |
|---|---|---|
| `ch04-spatial-statistics/` | 4 | Moran's I, LISA, Getis-Ord Gi* |
| `ch05-gwr-mgwr/` | 5 | Geographically weighted regression |
| `ch06-fsqca/` | 6 | Fuzzy-set QCA (Python implementation, cross-validated against R `QCA` 3.25.3) |
| `ch07-remote-sensing/` | 7 | Spectral indices, classification, land surface temperature |
| `ch08-vgi-osm/` | 8 | OpenStreetMap completeness and bias correction |
| `ch09-ahp-family/` | 9 | AHP, ANP, fuzzy AHP, IPA |
| `ch10-spatial-ml-xai/` | 10 | Spatial block CV, SHAP, partial dependence |
| `ch11-text-and-image/` | 11 | Text classification, topic models, Green View Index |
| `shared/` | | Plotting style used by every figure |
| `docs/` | | Reproduction notes and verification status |

Chapters 1 to 3 and 12 to 17 are argument rather than procedure and have no code.

## About the sample data

Every dataset here is **synthetic, with the correct answer planted in advance**. That is deliberate. It lets you verify that a method recovers a structure you already know about before you apply it to data where you do not. Each chapter README states what was planted and what the analysis should return.

It also means no real city's data is redistributed here, so there are no data licensing constraints on reuse.

## Verifying the numbers

```bash
python verify_book_numbers.py    # every number in the book, checked against a fresh run
```

## Reproducing the book's numbers

Every figure quoted in the book comes from this code. Random seeds are fixed and stated in each module. If a number you get differs from the book, check the seed first, then the package versions in `requirements.txt`.

## Verification status

Results are reproduced by running the code. Cross-validation against established reference software is in progress and tracked in `docs/verification.md`. `ch06-fsqca/fsqca.py` has been cross-validated against R's `QCA` package (version 3.25.3; script in `docs/cross_validate_fsqca.R`), agreeing to three decimal places. Comparison with the fsQCA 4.x desktop application has not yet been done.

## A note on how this was built

The code in this repository was developed with [Claude](https://claude.ai) (Anthropic). The analysis choices, the structure, and the argument are the author's. See the AI use declaration in the book's front matter.

## Licence

Code is MIT. Synthetic data is CC0 1.0. You may use, modify, and redistribute both, including commercially, without asking.

If you use this material in published work, a citation is appreciated but not required:

> Lee, J. (2026). *Starting With What You Have: Quantitative and Spatial Methods for Urban Research in the Global South*.

## Reporting problems

Open an issue. Reports that a published number does not reproduce are especially welcome, and will be acknowledged in `docs/verification.md`.
