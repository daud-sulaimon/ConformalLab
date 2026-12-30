"""Split conformal prediction with the LAC, APS and RAPS scores.

Works on any classifier's probabilities. Nothing here knows about CLIP or ImageNet.
"""

import math

import numpy as np

SCORES = ("lac", "aps", "raps")
RAPS_PENALTY = 0.01
RAPS_FREE_RANKS = 5


def conformal_threshold(scores: np.ndarray, alpha: float) -> float:
    """The k-th smallest calibration score, where k = ceil((n + 1)(1 - alpha)).

    With too few scores for the requested coverage, the threshold is infinite and every class is
    included, which is what the coverage guarantee needs.
    """
    k = math.ceil((len(scores) + 1) * (1 - alpha))
    return float(np.sort(scores)[k - 1]) if k <= len(scores) else math.inf


def numpy_higher_threshold(scores: np.ndarray, alpha: float) -> float:
    """The threshold used in the dissertation, kept so its results can be reproduced.

    This is a common recipe, but it usually lands one rank too high: NumPy places the q-quantile at
    position q * (n - 1), not q * n, and "higher" then rounds up.
    """
    level = math.ceil((len(scores) + 1) * (1 - alpha)) / len(scores)
    return float(np.quantile(scores, min(level, 1.0), method="higher"))


class RankedProbabilities:
    """Probabilities with the sorting that APS and RAPS need, done once and reused."""

    def __init__(self, probs: np.ndarray):
        order = np.argsort(-probs, axis=1)
        in_order = np.take_along_axis(probs, order, axis=1)
        self.probs = probs
        self.mass_above = np.empty_like(probs)
        self.rank = np.empty(probs.shape, dtype=np.int64)
        np.put_along_axis(self.mass_above, order, np.cumsum(in_order, axis=1) - in_order, axis=1)
        np.put_along_axis(self.rank, order, np.arange(1, probs.shape[1] + 1)[None, :], axis=1)

    def __len__(self) -> int:
        return len(self.probs)

    def __getitem__(self, rows) -> "RankedProbabilities":
        subset = object.__new__(RankedProbabilities)
        subset.probs = self.probs[rows]
        subset.mass_above = self.mass_above[rows]
        subset.rank = self.rank[rows]
        return subset


def score_all_classes(ranked: RankedProbabilities, score: str, u: np.ndarray) -> np.ndarray:
    """The nonconformity score of every class. Lower means a better fit.

    u holds one number between 0 and 1 for each row. Drawing it at random gives APS and RAPS as
    published. Setting it to 1 gives the simpler deterministic version.
    """
    if score == "lac":
        return 1 - ranked.probs
    values = ranked.mass_above + u[:, None] * ranked.probs
    if score == "raps":
        values = values + RAPS_PENALTY * np.maximum(0, ranked.rank - RAPS_FREE_RANKS)
    return values


class ConformalClassifier:
    """Turns class probabilities into prediction sets.

    >>> classifier = ConformalClassifier("aps", alpha=0.1).calibrate(cal_probs, cal_labels)
    >>> sets = classifier.predict(test_probs)  # True where a class is in the set

    keep_top_class puts the most likely class in every set. Without it a set can be empty, which
    makes scores hard to compare: APS and RAPS implementations usually keep it and LAC ones do not.
    """

    def __init__(
        self,
        score: str = "lac",
        alpha: float = 0.1,
        *,
        randomized: bool = True,
        keep_top_class: bool = True,
        seed: int = 0,
        threshold_rule=conformal_threshold,
    ):
        if score not in SCORES:
            raise ValueError(f"score must be one of {SCORES}, not {score!r}")
        if not 0 < alpha < 1:
            raise ValueError(f"alpha must be between 0 and 1, not {alpha}")
        self.score = score
        self.alpha = alpha
        self.randomized = randomized
        self.keep_top_class = keep_top_class
        self.threshold: float | None = None
        self._threshold_rule = threshold_rule
        self._rng = np.random.default_rng(seed)

    def calibrate(self, probs, labels: np.ndarray) -> "ConformalClassifier":
        ranked = _ranked(probs)
        if len(ranked) != len(labels):
            raise ValueError(f"{len(ranked)} rows of probabilities but {len(labels)} labels")
        scores = score_all_classes(ranked, self.score, self._draw(len(ranked)))
        self.threshold = self._threshold_rule(scores[np.arange(len(labels)), labels], self.alpha)
        return self

    def predict(self, probs) -> np.ndarray:
        if self.threshold is None:
            raise RuntimeError("call calibrate() before predict()")
        ranked = _ranked(probs)
        if self.score == "lac":
            # The same as scores <= threshold, without the rounding from 1 - probability.
            sets = ranked.probs >= 1 - self.threshold
        else:
            sets = score_all_classes(ranked, self.score, self._draw(len(ranked))) <= self.threshold
        if self.keep_top_class:
            sets |= ranked.rank == 1
        return sets

    def widen(self, scale: float) -> "ConformalClassifier":
        """Lower the probability needed for a class to be included. LAC only; see entropy_scale."""
        if self.score != "lac":
            raise ValueError("entropy scaling is only defined for the LAC score")
        self.threshold = 1 - (1 - self.threshold) / scale
        return self

    def _draw(self, n: int) -> np.ndarray:
        return self._rng.uniform(size=n) if self.randomized else np.ones(n)


def entropy_scale(probs: np.ndarray, alpha: float = 0.1, power: int = 2) -> float:
    """How far to widen a source threshold, from unlabelled target predictions (ECP).

    Follows Kasa et al. (2025): a high quantile of the predictive entropy, raised to a power and
    never below 1. Power 1 is their linear version and power 2 their quadratic one.
    """
    entropy = -(probs * np.log(probs + 1e-12)).sum(axis=1)
    return max(1.0, float(np.quantile(entropy, 1 - alpha)) ** power)


def _ranked(probs) -> RankedProbabilities:
    return probs if isinstance(probs, RankedProbabilities) else RankedProbabilities(probs)
