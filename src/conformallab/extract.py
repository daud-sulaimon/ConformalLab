"""Rebuild embeddings from the original images, to check the saved ones.

Needs the extra packages: pip install -e ".[extract]". ImageNet also needs a Hugging Face account
that has accepted its licence. The image order comes from the seed, but it can change between
versions of the datasets library: embeddings/versions.txt lists the ones that were used.
"""

import random
from pathlib import Path

import numpy as np
import open_clip
import torch
from datasets import load_dataset

from conformallab.data import load_classes

ARCHITECTURES = {
    "vit-b-32": "ViT-B-32-quickgelu",  # OpenAI's weights need the QuickGELU versions
    "vit-b-16": "ViT-B-16-quickgelu",
    "vit-l-14": "ViT-L-14-quickgelu",
}
# Hugging Face name, split, image column, label column
SOURCES = {
    "imagenet": ("ILSVRC/imagenet-1k", "validation", "image", "label"),
    "imagenet_v2": ("clip-benchmark/wds_imagenetv2", "test", "webp", "cls"),
    "imagenet_r": ("clip-benchmark/wds_imagenet-r", "test", "jpg", "cls"),
    "imagenet_a": ("clip-benchmark/wds_imagenet-a", "test", "jpg", "cls"),
}
SIZE = 1000
SEED = 42
BATCH_SIZE = 32


def sample_images(dataset: str) -> list[tuple]:
    name, split, image, label = SOURCES[dataset]
    stream = load_dataset(name, split=split, streaming=True)
    if dataset != "imagenet":
        # These files are grouped by class: without this, 1,000 images cover only a few classes.
        stream = stream.shuffle(seed=SEED, buffer_size=50_000)
    items = [(example[image], example[label]) for example in stream.take(SIZE)]
    random.Random(SEED).shuffle(items)
    return items


@torch.no_grad()
def embed(model: str, dataset: str) -> dict[str, np.ndarray]:
    architecture = ARCHITECTURES[model]
    clip, _, preprocess = open_clip.create_model_and_transforms(architecture, pretrained="openai")
    clip.eval()
    items = sample_images(dataset)
    batches = [
        torch.stack([preprocess(image.convert("RGB")) for image, _ in items[i : i + BATCH_SIZE]])
        for i in range(0, len(items), BATCH_SIZE)
    ]
    images = torch.cat([clip.encode_image(batch) for batch in batches])
    prompts = [f"a photo of a {name}." for name in load_classes()["names"]]
    text = clip.encode_text(open_clip.get_tokenizer(architecture)(prompts))
    return {
        "images": torch.nn.functional.normalize(images, dim=-1).numpy(),
        "labels": np.array([label for _, label in items]),
        "text": torch.nn.functional.normalize(text, dim=-1).numpy(),
    }


def compare_with_saved(model: str, dataset: str, folder: Path) -> None:
    rebuilt = embed(model, dataset)
    with np.load(Path(folder) / f"{model}.npz") as saved:
        same_images = np.array_equal(rebuilt["labels"], saved[f"{dataset}_labels"])
        similarity = (rebuilt["images"] * saved[dataset]).sum(axis=1).min()
        text_similarity = (rebuilt["text"] * saved["text"]).sum(axis=1).min()
    print(f"Same images in the same order: {'yes' if same_images else 'no'}")
    print(f"Lowest similarity to the saved embeddings: images {similarity:.4f}")
    print(f"Lowest similarity to the saved embeddings: class names {text_similarity:.4f}")
    if not same_images or min(similarity, text_similarity) < 0.999:
        raise SystemExit("The rebuilt embeddings are different.")
    print("The saved embeddings are confirmed.")
