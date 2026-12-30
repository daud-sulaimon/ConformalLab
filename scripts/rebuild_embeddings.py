"""Rebuild ConformalLab's cached embeddings and check them against the saved results.

Run it from the main ConformalLab folder:

    hf auth login                                          (only needed for ImageNet)
    PYTHONPATH=. python scripts/rebuild_embeddings.py

It uses the project's own dataset loaders, seed and CLIP wrapper, so the images and their order should
match the original experiments. Finished datasets are skipped, so it is safe to run again.
Add --all-models to include two larger CLIP models as well. That takes much longer.
"""

import argparse
import json
import zipfile
from pathlib import Path

import numpy as np

from src.conformal.split_cp import SplitConformalMethod
from src.datasets.imagenet import ImageNetDataset
from src.datasets.imagenet_a import ImageNetADataset
from src.datasets.imagenet_a_class_mapping import load_imagenet_a_local_to_full_mapping
from src.datasets.imagenet_class_names import load_imagenet_class_names
from src.datasets.imagenet_r import ImageNetRDataset
from src.datasets.imagenet_r_class_mapping import load_imagenet_r_local_to_full_mapping
from src.datasets.imagenet_v2 import ImageNetV2Dataset
from src.embeddings.cache import EmbeddingCache
from src.embeddings.extractor import _extract_from_loader
from src.metrics.coverage import coverage_report
from src.models.clip_model import CLIPModel

SUBSET_SIZE = 1000
FOLDER = Path("embeddings")
DATASETS = ("imagenet", "imagenet_v2", "imagenet_r", "imagenet_a")

# Cache prefix -> OpenCLIP architecture. "clip" is the model used in the dissertation.
MODELS = {"clip": "ViT-B-32-quickgelu"}
LARGER_MODELS = {"clip_b16": "ViT-B-16-quickgelu", "clip_l14": "ViT-L-14-quickgelu"}

# Saved results to compare with: experiment folder for each dataset.
SAVED = {
    "imagenet": "EXP001-lac",
    "imagenet_v2": "EXP002-lac",
    "imagenet_r": "EXP003-lac",
    "imagenet_a": "EXP004-lac",
}


def splits_for(name):
    return ("calibration", "test") if name == "imagenet" else ("test",)


def load_dataset(name, class_names):
    if name == "imagenet":
        dataset = ImageNetDataset(subset_size=SUBSET_SIZE)
    else:
        loader = {
            "imagenet_v2": ImageNetV2Dataset,
            "imagenet_r": ImageNetRDataset,
            "imagenet_a": ImageNetADataset,
        }[name]
        dataset = loader(class_names=class_names, subset_size=SUBSET_SIZE)
    dataset.load()
    return dataset


def extract(name, models, class_names, cache):
    missing = [
        prefix
        for prefix in models
        if not all(cache.exists(f"{prefix}_{name}_{split}") for split in splits_for(name))
    ]
    if not missing:
        print(f"{name}: already done")
        return
    dataset = load_dataset(name, class_names)
    for prefix in missing:
        dataset._transform = models[prefix].preprocess
        for split in splits_for(name):
            images = dataset.calibration_loader() if split == "calibration" else dataset.test_loader()
            embeddings, labels = _extract_from_loader(images, models[prefix])
            cache.save(f"{prefix}_{name}_{split}", embeddings, labels)


def probabilities(embeddings, text, scale):
    logits = scale * (embeddings @ text.T)
    exp = np.exp(logits - logits.max(axis=1, keepdims=True))
    return exp / exp.sum(axis=1, keepdims=True)


def check(cache):
    """Repeat the frozen-threshold experiment and compare it with the saved results."""
    if not cache.exists("clip_imagenet_calibration"):
        print("\nNot checked: this needs the ImageNet embeddings.")
        return
    saved_text = np.load(FOLDER / "clip_text.npz")
    text, scale = saved_text["embeddings"], float(saved_text["logit_scale"])
    embeddings, labels = cache.load("clip_imagenet_calibration")
    method = SplitConformalMethod(alpha=0.1)
    method.calibrate(probabilities(embeddings, text, scale), labels)

    mappings = {
        "imagenet_r": load_imagenet_r_local_to_full_mapping,
        "imagenet_a": load_imagenet_a_local_to_full_mapping,
    }
    print(f"\n{'dataset':<12} {'saved':>7} {'rebuilt':>8}")
    all_match = True
    for name, experiment in SAVED.items():
        if not cache.exists(f"clip_{name}_test"):
            print(f"{name:<12} {'missing':>16}")
            all_match = False
            continue
        embeddings, labels = cache.load(f"clip_{name}_test")
        active = text
        if name in mappings:
            mapping = mappings[name]()
            active = text[[mapping[i] for i in range(len(mapping))]]
        sets = method.predict_sets(probabilities(embeddings, active, scale))
        rebuilt = coverage_report(sets, labels, alpha=0.1)["empirical_coverage"]
        saved = json.loads(Path("results", experiment, "coverage.json").read_text())
        saved = saved["empirical_coverage"]
        match = abs(rebuilt - saved) < 0.0015
        all_match &= match
        print(f"{name:<12} {saved:>7.3f} {rebuilt:>8.3f}  {'match' if match else 'DIFFERENT'}")
    if all_match:
        print("\nEverything matches the saved results.")
    else:
        print("\nSome results differ or are missing. Send the zip anyway, with this output.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--all-models", action="store_true", help="include two larger CLIP models")
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    args = parser.parse_args()

    class_names = load_imagenet_class_names()
    cache = EmbeddingCache(FOLDER)
    models = {}
    for prefix, architecture in (MODELS | (LARGER_MODELS if args.all_models else {})).items():
        model = CLIPModel(model_name=architecture)
        model.load()
        np.savez(
            FOLDER / f"{prefix}_text.npz",
            embeddings=model.encode_text(class_names).cpu().numpy(),
            logit_scale=model.logit_scale,
        )
        models[prefix] = model

    failed = []
    for name in args.datasets:
        try:
            extract(name, models, class_names, cache)
        except Exception as error:  # carry on, so one dataset cannot lose the others
            failed.append(name)
            print(f"{name}: FAILED: {error}")

    check(cache)
    with zipfile.ZipFile("embeddings.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(FOLDER.glob("clip*")):
            archive.write(path, path.name)
    print(f"\nWrote {Path('embeddings.zip').resolve()}")
    if failed:
        raise SystemExit(f"Still needed: {', '.join(failed)}. Fix the problem and run this again.")


if __name__ == "__main__":
    main()
