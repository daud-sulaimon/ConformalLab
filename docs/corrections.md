# What changed since the dissertation

After the dissertation was marked, I went back over the code and found two problems. I fixed both, reran
the experiments, and added two larger CLIP models. The dissertation's main conclusions hold, but some of
its numbers were too dramatic.

`tests/test_results.py` runs the new code with the old settings and gets the dissertation's numbers, so the
differences below come from these fixes and not from the rewrite.

## 1. The threshold was one rank too high

Split conformal prediction uses the *k*-th smallest calibration score, where *k* = ⌈(*n* + 1)(1 − *α*)⌉.
The code asked NumPy for the *k*/*n* quantile with `method="higher"`, a widely used recipe. NumPy places
that quantile at position (*k*/*n*)(*n* − 1) and rounds up, which usually gives the score after the one
intended.

The error is on the safe side, so sets were slightly too large. It matters most with few labels. With 25,
the code always used the largest score. On simulated data:

| Labels | Expected coverage | Coverage with the old code |
|---|---|---|
| 25 | 92.3% | 96.2% |
| 50 | 90.2% | 92.2% |
| 100 | 90.1% | 91.1% |
| 250 | 90.0% | 90.4% |

This explains much of the unexpected peak at 25 labels, which the dissertation's README put down to small
samples.

## 2. Empty sets were treated differently in different places

A strict threshold can leave a set empty. APS and RAPS always kept the most likely class. LAC kept it in one
script but not in another, so the dissertation gives two results for the same thing: 4.6% in section 5.4 and
28.3% in section 5.7. Now every method always keeps the most likely class.

## What this did to the results

These are for CLIP ViT-B/32.

| Result | Dissertation | Corrected |
|---|---|---|
| Largest loss from filtering, LAC | 48 points | 8 points |
| LAC on ImageNet-A, confident predictions only | 4.6% or 28.3% | 28.3% |
| Quadratic entropy scaling on ImageNet-A | 91.7% | 91.2% |
| 25 real labels on ImageNet-A | 94.5% | 89.2% |

Filtering still lowers LAC's coverage every time. But the collapse towards zero came from empty sets.
With the top class kept, filtering leaves LAC with little more than that class.

## What the larger models added

- The opposite effects of filtering appear in all three models.
- Quadratic entropy scaling passes on ImageNet-A for ViT-B/32 only. It overshoots for ViT-B/16 (92.6%) and
  ViT-L/14 (93.5%). The linear version passes for ViT-L/14 only, and neither passes for ViT-B/16. The dissertation blamed only the severity of the
  shift. The model matters too.

## Corrections to the text

- Section 5.4 gives the range for random selection with real labels as 0.905 to 0.938. It should go up to
  0.948. The largest loss from filtering with pseudo-labels is given as −0.59. It should be −0.48.
- The pass mark is called "pre-registered". It was never registered publicly. It was committed on 20 August
  2026, before the strategies were compared (31 August) but after the first runs with real labels (17
  August).
- The dissertation says it knows of only one earlier study of conformal prediction with zero-shot
  vision-language models. There are others, including Fillioux et al., which it cites.
- The entropy-weighted method in section 5.6 is not included here, because its code was not kept.
- The provenance test compared a saved file with a fixed number, and never ran the code. The new tests do.
