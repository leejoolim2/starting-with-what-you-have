# Chapter 8. Volunteered geographic information

OSM completeness estimation, bias correction, and street orientation entropy.

## Run it

```bash
pip install -r ../requirements.txt
python vgi_toolkit.py
```

Or open `notebooks/` in Google Colab, which needs no installation.

## Expected result

Naive OSM inverts the density ranking; contributor count predicts completeness at r = 0.959.
The correction in Step 6 does not use the full ground truth: `estimate_completeness()` fits completeness on six reference zones (two per zone type) against the attribute-completeness proxy, predicts it for all 36 zones, and `adjust_for_completeness()` divides by the estimate (corrected means 512 / 183 / 632 against true 512 / 180 / 635).

## Contents

| Path | What it is |
|---|---|
| `*.py` | Analysis module used by the chapter |
| `notebooks/` | Colab-ready walkthrough |
| `data/` | Synthetic sample data with a known answer planted in it |
| `figures/` | The figure printed in the book |

## Licence

Code: MIT. Data: CC0 1.0.
