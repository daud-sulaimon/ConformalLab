import math

import numpy as np
import pytest

from conformallab import ConformalClassifier, entropy_scale
from conformallab.conformal import SCORES, conformal_threshold, numpy_higher_threshold


def fake_classifier(size: int, classes: int = 10, seed: int = 0):
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, classes, size)
    logits = rng.normal(size=(size, classes))
    logits[np.arange(size), labels] += 1.5
    probs = np.exp(logits)
    return probs / probs.sum(axis=1, keepdims=True), labels


def covered(sets, labels):
    return sets[np.arange(len(labels)), labels].mean()


@pytest.mark.parametrize("score", SCORES)
def test_coverage_is_at_least_the_target_on_average(score):
    coverage = []
    for seed in range(200):
        probs, labels = fake_classifier(600, seed=seed)
        classifier = ConformalClassifier(score, alpha=0.1, seed=seed, keep_top_class=False)
        sets = classifier.calibrate(probs[:100], labels[:100]).predict(probs[100:])
        coverage.append(covered(sets, labels[100:]))
    # The theory says between 0.90 and 0.90 + 1/101 when no class is forced in.
    assert 0.895 <= np.mean(coverage) <= 0.915


def test_the_threshold_uses_the_right_rank():
    scores = np.arange(1, 26)  # 25 scores, so the rank should be ceil(26 * 0.9) = 24
    assert conformal_threshold(scores, alpha=0.1) == 24
    assert numpy_higher_threshold(scores, alpha=0.1) == 25


def test_too_few_calibration_images_give_full_sets():
    probs, labels = fake_classifier(20)
    classifier = ConformalClassifier("lac", alpha=0.1).calibrate(probs[:5], labels[:5])
    assert classifier.threshold == math.inf
    assert classifier.predict(probs).all()


def test_scores_match_a_worked_example():
    probs = np.array([[0.5, 0.3, 0.2]])

    def threshold(score, label):
        classifier = ConformalClassifier(score, alpha=0.5, randomized=False)
        return classifier.calibrate(probs, np.array([label])).threshold

    assert threshold("lac", 1) == pytest.approx(0.7)
    assert threshold("aps", 0) == pytest.approx(0.5)
    assert threshold("aps", 2) == pytest.approx(1.0)


def test_raps_penalises_low_ranked_classes():
    probs = np.full((1, 10), 0.1) - np.arange(10) * 1e-6
    aps = ConformalClassifier("aps", 0.5, randomized=False).calibrate(probs, np.array([7]))
    raps = ConformalClassifier("raps", 0.5, randomized=False).calibrate(probs, np.array([7]))
    assert raps.threshold - aps.threshold == pytest.approx(0.03)  # rank 8 is 3 past the free 5


def test_keeping_the_top_class_only_changes_sets_without_it():
    probs, labels = fake_classifier(300)
    confident = probs.max(axis=1) > 0.7  # calibrating on these alone makes the threshold strict
    sets = {
        keep: ConformalClassifier("lac", keep_top_class=keep)
        .calibrate(probs[confident], probs[confident].argmax(axis=1))
        .predict(probs)
        for keep in (True, False)
    }
    assert (sets[False].sum(axis=1) == 0).any()
    assert (sets[True].sum(axis=1) >= 1).all()
    has_top = sets[False][np.arange(300), probs.argmax(axis=1)]
    assert np.array_equal(sets[True][has_top], sets[False][has_top])


def test_entropy_scaling_widens_sets_and_never_narrows_them():
    probs, labels = fake_classifier(400)
    plain = ConformalClassifier("lac").calibrate(probs[:200], labels[:200]).predict(probs[200:])
    for power in (1, 2):
        scale = entropy_scale(probs[200:], power=power)
        assert scale >= 1
        widened = ConformalClassifier("lac").calibrate(probs[:200], labels[:200]).widen(scale)
        assert (widened.predict(probs[200:]) >= plain).all()
    certain = np.eye(10)
    assert entropy_scale(certain) == 1


@pytest.mark.parametrize("arguments", [{"score": "other"}, {"alpha": 0}, {"alpha": 1}])
def test_bad_settings_are_refused(arguments):
    with pytest.raises(ValueError):
        ConformalClassifier(**arguments)


def test_misuse_is_reported():
    probs, labels = fake_classifier(10)
    with pytest.raises(RuntimeError):
        ConformalClassifier().predict(probs)
    with pytest.raises(ValueError):
        ConformalClassifier().calibrate(probs, labels[:5])
    with pytest.raises(ValueError):
        ConformalClassifier("aps").calibrate(probs, labels).widen(2)
