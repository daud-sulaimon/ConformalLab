"""Turn the cached CLIP embeddings into class probabilities."""

import json
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

import numpy as np

from conformallab.conformal import RankedProbabilities

MODELS = {"vit-b-32": "ViT-B/32", "vit-b-16": "ViT-B/16", "vit-l-14": "ViT-L/14"}
DATASETS = {
    "imagenet": "ImageNet",
    "imagenet_v2": "ImageNet-V2",
    "imagenet_r": "ImageNet-R",
    "imagenet_a": "ImageNet-A",
}
CALIBRATION_SIZE = 500  # the first 500 ImageNet rows set the source threshold


@dataclass
class Dataset:
    ranked: RankedProbabilities
    labels: np.ndarray

    def __post_init__(self):
        self.predicted = self.probs.argmax(axis=1)
        self.confidence = self.probs.max(axis=1)

    @property
    def probs(self) -> np.ndarray:
        return self.ranked.probs

    @property
    def accuracy(self) -> float:
        return float((self.predicted == self.labels).mean())


def load_classes() -> dict:
    """ImageNet's class names, and which of them ImageNet-R and ImageNet-A use."""
    return json.loads(resources.files("conformallab").joinpath("classes.json").read_text("utf-8"))


def load_model(model: str, folder: Path = Path("embeddings")) -> dict[str, Dataset]:
    path = Path(folder) / f"{model}.npz"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run this from the main ConformalLab folder.")
    classes = load_classes()
    datasets = {}
    with np.load(path) as saved:
        for name in DATASETS:
            text = saved["text"]
            if name in classes:  # these two only contain 200 of ImageNet's classes
                text = text[classes[name]]
            logits = float(saved["logit_scale"]) * (saved[name] @ text.T)
            labels = saved[f"{name}_labels"].astype(np.int64)
            datasets[name] = Dataset(RankedProbabilities(softmax(logits)), labels)
    return datasets


def softmax(logits: np.ndarray) -> np.ndarray:
    exp = np.exp(logits - logits.max(axis=1, keepdims=True))
    return exp / exp.sum(axis=1, keepdims=True)
