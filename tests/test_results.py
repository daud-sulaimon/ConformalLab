"""Recompute the published numbers from the embeddings."""

import json
from pathlib import Path

import pytest

from conformallab import experiments
from conformallab.data import MODELS, load_model

ROOT = Path(__file__).parent.parent
SMALL = 0.0006  # the saved files are rounded


def read(path: str):
    return json.loads((ROOT / "results" / path).read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def vit_b_32():
    return load_model("vit-b-32", ROOT / "embeddings")


@pytest.mark.parametrize("model", MODELS)
def test_saved_results_are_up_to_date(model):
    datasets = load_model(model, ROOT / "embeddings")
    fresh = {
        name: experiments.strategies(data, datasets["imagenet"]) for name, data in datasets.items()
    }
    saved = read(f"{model}.json")
    for dataset, results in fresh.items():
        for strategy, result in results.items():
            assert result == pytest.approx(saved[dataset]["strategies"][strategy], abs=0.02)


def test_the_dissertations_pseudo_label_results_are_reproduced(vit_b_32):
    fresh = {
        (name, result["score"], result["confidence"]): result
        for name, data in vit_b_32.items()
        for result in experiments.filtering(data, experiments.DISSERTATION)
    }
    checked = 0
    for file, columns in {
        "filtering": {"pseudo_coverage_mean": "pseudo", "true_coverage_mean": "true"},
        "random_true_labels": {"random_true_coverage_mean": "random_true"},
        "random_pseudo_labels": {"random_pseudo_coverage_mean": "random_pseudo"},
    }.items():
        for row in read(f"dissertation/{file}.json"):
            result = fresh[row["dataset"], row["method"], row["threshold"]]
            for column, name in columns.items():
                assert result[name]["coverage"] == pytest.approx(row[column], abs=SMALL)
                checked += 1
    assert checked == 168


def test_the_dissertations_comparison_table_is_reproduced(vit_b_32):
    fresh = experiments.strategies(
        vit_b_32["imagenet_a"], vit_b_32["imagenet"], experiments.DISSERTATION
    )
    names = {
        "frozen_source": "source",
        "ECP1": "ecp1",
        "ECP2": "ecp2",
        "pseudo_calibration": "pseudo",
        "pseudo_filtered_0.9": "pseudo_confident",
        **{f"labelled_N{n}": f"labels_{n}" for n in experiments.LABEL_BUDGETS},
    }
    rows = read("dissertation/strategies_imagenet_a.json")
    assert len(rows) == len(names)
    for row in rows:
        result = fresh[names[row["regime"]]]
        assert result["coverage"] == pytest.approx(row["coverage_mean"], abs=SMALL)
        assert result["sd"] == pytest.approx(row["coverage_std"], abs=SMALL)
        assert result["set_size"] == pytest.approx(row["set_size_mean"], abs=0.01)


def test_the_dissertations_deterministic_scores_are_reproduced(vit_b_32):
    for name, data in vit_b_32.items():
        fresh = experiments.randomisation(data, vit_b_32["imagenet"], experiments.DISSERTATION)
        for row in read("dissertation/randomisation.json"):
            if row["dataset"] == name and not row["randomize"]:
                result = fresh[row["method"]]["deterministic"]
                assert result["coverage"] == pytest.approx(row["coverage"], abs=SMALL)


@pytest.mark.parametrize("model", MODELS)
def test_what_filtering_can_and_cannot_do(model):
    for dataset in read(f"{model}.json").values():
        for result in dataset["filtering"]:
            if result["score"] != "lac":
                assert result["pseudo"]["coverage"] <= result["ceiling"]["coverage"]
            elif result["confidence"] >= 0.5:
                # Only the top class is left, so this is the model's accuracy.
                assert result["pseudo"]["set_size"] == 1
