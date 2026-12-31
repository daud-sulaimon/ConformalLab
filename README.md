# ConformalLab: Can AI tell when it's unsure?

[![CI](https://github.com/daud-sulaimon/ConformalLab/actions/workflows/ci.yml/badge.svg)](https://github.com/daud-sulaimon/ConformalLab/actions/workflows/ci.yml)

**When an AI model meets unfamiliar images, can it still tell you honestly how unsure it is?**

Conformal prediction makes a classifier return a set of possible answers, sized so that the right one
is included, say, 90% of the time. That promise breaks when the images change. The standard repair
needs freshly labelled images, which are often not available.

This project tests repairs that need **no labels**, using three CLIP models on four versions of
ImageNet, from ordinary photos to ones chosen to fool classifiers.

**[Explore the results](https://daud-sulaimon.github.io/ConformalLab/)** ·
**[Read the paper](https://daud-sulaimon.github.io/ConformalLab/paper.pdf)** (4 pages) ·
**[Read the dissertation](https://daud-sulaimon.github.io/ConformalLab/dissertation.pdf)** (26 pages)

![Effect of keeping only confident predictions](docs/images/filtering.png)

## What I found

- **The promise breaks badly on hard images.** On ImageNet-A, a 90% target becomes 70% for CLIP
  ViT-B/32. Larger models lose less: 78% for ViT-B/16 and 86% for ViT-L/14.
- **The usual advice can backfire.** Calibrating on the model's own predictions works poorly, and a
  common suggestion is to keep only the confident ones. That raised coverage for two scoring methods
  (APS and RAPS) and lowered it for the third (LAC) in all 108 comparisons. Even with
  its help, coverage on ImageNet-A never got past 86%.
- **Using the model's uncertainty works better, but needs tuning.** Widening the sets according to the
  model's entropy brings ViT-B/32 from 70% to 91% on ImageNet-A with no labels. The same setting
  overshoots on the other two models and on easier images.

**So there is no label-free repair here that works everywhere.** What helps depends on the scoring
method, the model, and how different the new images are.

![Entropy scaling on ImageNet-A for three models](docs/images/entropy_scaling.png)

### Why filtering has opposite effects

LAC scores an answer by how *unlikely* the model thinks it is. APS adds up probability from the most
likely answer down. When the "label" is the model's own top answer with probability *p*, LAC's score is
1 − *p* and APS's grows with *p*. Keeping only confident predictions therefore pushes the two thresholds
in opposite directions.

[The paper](https://daud-sulaimon.github.io/ConformalLab/paper.pdf) proves this, and shows that APS and RAPS have a ceiling that no filter can
pass.

## Try it

Everything runs on a laptop in seconds, because the CLIP embeddings are included.

```bash
git clone https://github.com/daud-sulaimon/ConformalLab.git
cd ConformalLab
pip install -e .
conformallab compare                                       # every strategy on ImageNet-A
conformallab compare --model vit-l-14 --dataset imagenet_r
conformallab reproduce                                     # rerun every experiment
python scripts/build_page.py                               # rebuild the results page
```

```
CLIP ViT-B/32 on ImageNet-A (accuracy 28.5%)
Target coverage 90%. To pass: within 2 points on average, and SD of 3 points or less.

Strategy                             Labels  Coverage     SD  Set size  Result
Leave the source threshold alone          0     69.7%    1.6       9.4  -
Entropy scaling, linear (ECP1)            0     81.9%    1.6      20.4  -
Entropy scaling, quadratic (ECP2)         0     91.2%    1.3      38.6  pass
The model's own predictions               0     34.3%    1.6       1.3  -
Its confident predictions (0.9+)          0     28.3%    1.3       1.0  -
...
250 real labels                         250     89.9%    2.8      35.8  pass
```

### Use it with your own classifier

The core works on any model's probabilities.

```python
from conformallab import ConformalClassifier

classifier = ConformalClassifier("aps", alpha=0.1).calibrate(calibration_probs, calibration_labels)
sets = classifier.predict(new_probs)  # one row per image, True where a class is in the set
```

## How the experiments work

- **Data:** 1,000 images each from ImageNet, ImageNet-V2, ImageNet-R and ImageNet-A.
- **Splits:** each result averages 20 random splits, with up to 250 images to calibrate on and 500 to
  test on.
- **Fair comparisons:** filtering also leaves fewer images, so each filtered result is compared with the
  same number of images picked at random.
- **Checks:** the tests confirm the 90% guarantee on simulated data, recompute the published results,
  and reproduce the original dissertation's numbers using its original settings.

## Limits

- 1,000 images per dataset is a small sample, and the 20 splits reuse the same images.
- Only CLIP models were tested, and only on ImageNet-style photos.
- Meeting the pass mark does not restore the formal guarantee. It is a practical test.
- The pass mark also favours methods with steady results. Even perfect calibration on 50 labels would
  meet it only about 5% of the time, and on 100 labels about 43%, so do not read the smallest passing
  number of labels as a requirement.
- Passing can be costly. On ImageNet-A, ViT-B/32 needs about 39 of 200 classes in each set.

## Background

This began as my MSc dissertation at UWE Bristol, *Target-Free Conformal Adaptation for Zero-Shot
Vision-Language Models Under Distribution Shift* ([revised version](https://daud-sulaimon.github.io/ConformalLab/dissertation.pdf)). After it was marked I corrected two problems and added
the two larger models. [What changed and why](docs/corrections.md) lists every difference. The
[original code](https://github.com/daud-sulaimon/ConformalLab/tree/51972f98354fb933c4e535053173af40a48d6183)
is still in the history.

The methods come from other people's work:

- LAC: Sadinle, Lei and Wasserman (2019)
- APS: Romano, Sesia and Candès (2020)
- RAPS: Angelopoulos, Bates, Jordan and Malik (2020)
- Entropy scaling: Kasa, Zhang, Yang and Taylor (2025)
- Calibrating on predictions, and its risks: Angelman, Nizhar and Goldberger (2025); Siahkali, Verma and
  Gupta (2026)
- CLIP: Radford et al. (2021)
- The image sets: Recht et al. (2019) and Hendrycks et al. (2021)

The code is available under the [MIT licence](LICENSE). The images are not included. Their own licences
apply to them.
