"""Conformal prediction for classifiers, and experiments on it under distribution shift."""

from conformallab.conformal import ConformalClassifier, entropy_scale

__all__ = ["ConformalClassifier", "entropy_scale"]
