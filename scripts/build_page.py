"""Write docs/index.html from results/: python scripts/build_page.py"""

import json
from pathlib import Path

from conformallab.data import DATASETS, MODELS

ROOT = Path(__file__).parent.parent
DESCRIPTIONS = {
    "imagenet": "ImageNet (ordinary photos)",
    "imagenet_v2": "ImageNet-V2 (new photos, same recipe)",
    "imagenet_r": "ImageNet-R (art, cartoons, toys)",
    "imagenet_a": "ImageNet-A (photos that fool AI)",
}
STRATEGIES = [
    ("source", "No repair", True),
    ("pseudo", "Trust its own answers", True),
    ("pseudo_confident", "Trust only confident ones", True),
    ("ecp1", "Gentle entropy scaling", True),
    ("ecp2", "Strong entropy scaling", True),
    ("labels_25", "25 new labels", False),
    ("labels_100", "100 new labels", False),
    ("labels_250", "250 new labels", False),
]


def change(row: dict) -> float:
    return round(row["pseudo"]["coverage"] - row["random_pseudo"]["coverage"], 4)


results = {}
for model in MODELS:
    saved = json.loads((ROOT / "results" / f"{model}.json").read_text(encoding="utf-8"))
    results[model] = {
        dataset: {
            "accuracy": found["accuracy"],
            "strategies": {name: found["strategies"][name] for name, _, _ in STRATEGIES},
            "filtering": [
                {"score": row["score"], "confidence": row["confidence"], "change": change(row)}
                for row in found["filtering"]
                if row["confidence"] > 0
            ],
        }
        for dataset, found in saved.items()
    }

data = {
    "models": MODELS,
    "datasets": DATASETS,
    "descriptions": DESCRIPTIONS,
    "strategies": [{"id": id, "name": name, "free": free} for id, name, free in STRATEGIES],
    "results": results,
}
payload = json.dumps(data, separators=(",", ":"), ensure_ascii=False).replace("</", "<\\/")
template = (ROOT / "page" / "template.html").read_text(encoding="utf-8")
(ROOT / "docs" / "index.html").write_text(template.replace("__DATA__", payload), encoding="utf-8")
