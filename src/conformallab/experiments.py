"""The experiments. Each repeats 20 random splits: 250 images to calibrate on, 500 to test on."""

import math
from dataclasses import dataclass

import numpy as np

from conformallab.conformal import (
    SCORES,
    ConformalClassifier,
    conformal_threshold,
    entropy_scale,
    numpy_higher_threshold,
)
from conformallab.data import CALIBRATION_SIZE, Dataset

ALPHA = 0.1
DRAWS = 20
POOL_SIZE = 250
TEST_SIZE = 500
SEED = 42
CONFIDENCE_LEVELS = (0.0, 0.5, 0.7, 0.9)
LABEL_BUDGETS = (10, 25, 50, 100, 250)

# The pass mark: close to 90% on average, and steady between draws. See docs/corrections.md.
MAX_GAP = 0.02
MAX_SD = 0.03


@dataclass(frozen=True)
class Rules:
    """The two choices that were corrected after the dissertation."""

    threshold_rule: object = conformal_threshold
    keep_top_class: bool = True


CORRECTED = Rules()
DISSERTATION = Rules(numpy_higher_threshold, keep_top_class=False)


def passes(result: dict) -> bool:
    return abs(result["coverage"] - (1 - ALPHA)) <= MAX_GAP and result["sd"] <= MAX_SD


def splits(size: int):
    """Yield (draw, calibration pool, test set)."""
    for draw in range(DRAWS):
        order = np.random.default_rng(SEED + draw).permutation(size)
        yield draw, order[:POOL_SIZE], order[POOL_SIZE : POOL_SIZE + TEST_SIZE]


def measure(classifier: ConformalClassifier, data: Dataset, rows) -> tuple[float, float]:
    """Coverage and average set size."""
    sets = classifier.predict(data.ranked[rows])
    return sets[np.arange(len(sets)), data.labels[rows]].mean(), sets.sum(axis=1).mean()


def summarise(measurements: list[tuple[float, float]]) -> dict:
    coverage, size = np.array(measurements).T
    return {
        "coverage": round(float(coverage.mean()), 4),
        "sd": round(float(coverage.std()), 4),
        "set_size": round(float(size.mean()), 2),
    }


def filtering(data: Dataset, rules: Rules = CORRECTED) -> list[dict]:
    """Calibrate on the model's own predictions, keeping only confident ones.

    Filtering also shrinks the calibration set. To separate the two effects, each result is compared
    with the same number of images picked at random.

    APS and RAPS also get a ceiling. A predicted label scores u * p, which is never above u, so the
    threshold cannot beat the one from u alone. That is what a fully confident model would give.
    """

    def new_classifier(score: str, draw: int) -> ConformalClassifier:
        return ConformalClassifier(
            score,
            ALPHA,
            keep_top_class=rules.keep_top_class or score != "lac",
            seed=SEED + draw,
            threshold_rule=rules.threshold_rule,
        )

    def run(score: str, draw: int, rows, labels, test) -> tuple[float, float]:
        classifier = new_classifier(score, draw).calibrate(data.ranked[rows], labels[rows])
        return measure(classifier, data, test)

    def ceiling(score: str, draw: int, size: int, test) -> tuple[float, float]:
        classifier = new_classifier(score, draw)
        classifier.threshold = rules.threshold_rule(classifier._draw(size), ALPHA)
        return measure(classifier, data, test)

    results = []
    for score in SCORES:
        for level in CONFIDENCE_LEVELS:
            runs = {"pseudo": [], "true": [], "random_pseudo": [], "random_true": []}
            if score != "lac":
                runs["ceiling"] = []
            kept_sizes = []
            for draw, pool, test in splits(len(data.labels)):
                kept = pool[data.confidence[pool] >= level]
                kept_sizes.append(len(kept))
                if len(kept) >= 5:
                    runs["pseudo"].append(run(score, draw, kept, data.predicted, test))
                    runs["true"].append(run(score, draw, kept, data.labels, test))
                    if score != "lac":
                        runs["ceiling"].append(ceiling(score, draw, len(kept), test))
            size = round(np.mean(kept_sizes))
            for draw, pool, test in splits(len(data.labels)):
                picker = np.random.default_rng(SEED + draw + 900_000)
                chosen = picker.choice(pool, size=size, replace=False)
                runs["random_pseudo"].append(run(score, draw, chosen, data.predicted, test))
                runs["random_true"].append(run(score, draw, chosen, data.labels, test))
            results.append(
                {"score": score, "confidence": level, "images": size}
                | {name: summarise(values) for name, values in runs.items()}
            )
    return results


def strategies(data: Dataset, source: Dataset, rules: Rules = CORRECTED) -> dict[str, dict]:
    """Compare every way of adapting LAC to the target, on the same splits."""
    source_rows = np.arange(CALIBRATION_SIZE)
    runs: dict[str, list] = {}

    # The top class is always kept here, in the dissertation too.
    def calibrated(on: Dataset, rows, labels) -> ConformalClassifier:
        classifier = ConformalClassifier("lac", ALPHA, threshold_rule=rules.threshold_rule)
        return classifier.calibrate(on.ranked[rows], labels[rows])

    for draw, pool, test in splits(len(data.labels)):
        candidates = {"source": calibrated(source, source_rows, source.labels)}
        for power in (1, 2):
            scale = entropy_scale(data.probs[pool], ALPHA, power)
            widened = calibrated(source, source_rows, source.labels).widen(scale)
            candidates[f"ecp{power}"] = widened
        candidates["pseudo"] = calibrated(data, pool, data.predicted)
        confident = pool[data.confidence[pool] >= 0.9]
        if len(confident) >= 5:
            candidates["pseudo_confident"] = calibrated(data, confident, data.predicted)
        for budget in LABEL_BUDGETS:
            picker = np.random.default_rng(SEED + draw + budget * 7919)
            chosen = picker.choice(pool, size=budget, replace=False)
            candidates[f"labels_{budget}"] = calibrated(data, chosen, data.labels)
        for name, classifier in candidates.items():
            runs.setdefault(name, []).append(measure(classifier, data, test))

    results = {name: summarise(values) for name, values in runs.items()}
    return {name: result | {"passes": passes(result)} for name, result in results.items()}


def randomisation(data: Dataset, source: Dataset, rules: Rules = CORRECTED, seeds=range(5)) -> dict:
    """APS and RAPS as published, against the common deterministic shortcut."""
    calibration = np.arange(CALIBRATION_SIZE)
    is_source = data is source
    test = np.arange(CALIBRATION_SIZE if is_source else 0, len(data.labels))

    def run(score: str, randomized: bool, seed: int) -> tuple[float, float]:
        classifier = ConformalClassifier(
            score, ALPHA, randomized=randomized, seed=seed, threshold_rule=rules.threshold_rule
        )
        classifier.calibrate(source.ranked[calibration], source.labels[calibration])
        return measure(classifier, data, test)

    return {
        score: {
            "published": summarise([run(score, True, seed) for seed in seeds]),
            "deterministic": summarise([run(score, False, 0)]),
        }
        for score in ("aps", "raps")
    }


def chance_of_passing(budget: int, trials: int = 20_000, seed: int = 0) -> float:
    """How often perfect calibration on this many labels would meet the pass mark.

    Coverage after calibrating on n exchangeable images follows a beta distribution, and testing on
    500 images adds binomial noise. So this needs no data.
    """
    rng = np.random.default_rng(seed)
    k = math.ceil((budget + 1) * (1 - ALPHA))
    coverage = rng.beta(k, budget + 1 - k, size=(trials, DRAWS))
    observed = rng.binomial(TEST_SIZE, coverage) / TEST_SIZE
    close = np.abs(observed.mean(axis=1) - (1 - ALPHA)) <= MAX_GAP
    return float((close & (observed.std(axis=1) <= MAX_SD)).mean())


def run_all(datasets: dict[str, Dataset], rules: Rules = CORRECTED) -> dict:
    source = datasets["imagenet"]
    return {
        name: {
            "accuracy": round(data.accuracy, 4),
            "strategies": strategies(data, source, rules),
            "filtering": filtering(data, rules),
            "randomisation": randomisation(data, source, rules),
        }
        for name, data in datasets.items()
    }
