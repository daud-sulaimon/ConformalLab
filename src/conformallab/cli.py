import argparse
import json
from pathlib import Path

from conformallab import experiments
from conformallab.data import DATASETS, MODELS, load_model

STRATEGY_NAMES = {
    "source": "Leave the source threshold alone",
    "ecp1": "Entropy scaling, linear (ECP1)",
    "ecp2": "Entropy scaling, quadratic (ECP2)",
    "pseudo": "The model's own predictions",
    "pseudo_confident": "Its confident predictions (0.9+)",
    **{f"labels_{n}": f"{n} real labels" for n in experiments.LABEL_BUDGETS},
}


def main() -> None:
    parser = argparse.ArgumentParser(prog="conformallab")
    parser.add_argument("--embeddings", type=Path, default=Path("embeddings"))
    commands = parser.add_subparsers(dest="command", required=True)

    compare = commands.add_parser("compare", help="compare every strategy on one dataset")
    compare.add_argument("--model", choices=MODELS, default="vit-b-32")
    compare.add_argument("--dataset", choices=DATASETS, default="imagenet_a")

    reproduce = commands.add_parser("reproduce", help="rerun everything and rewrite results/")
    reproduce.add_argument("--output", type=Path, default=Path("results"))

    extract = commands.add_parser("extract", help="rebuild the embeddings from the images")
    extract.add_argument("--model", choices=MODELS, default="vit-b-32")
    extract.add_argument("--dataset", choices=DATASETS, required=True)

    args = parser.parse_args()
    if args.command == "compare":
        compare_strategies(args.model, args.dataset, args.embeddings)
    elif args.command == "reproduce":
        reproduce_all(args.embeddings, args.output)
    else:
        from conformallab.extract import compare_with_saved  # needs the "extract" packages

        compare_with_saved(args.model, args.dataset, args.embeddings)


def compare_strategies(model: str, dataset: str, folder: Path) -> None:
    datasets = load_model(model, folder)
    data = datasets[dataset]
    results = experiments.strategies(data, datasets["imagenet"])
    print(f"\nCLIP {MODELS[model]} on {DATASETS[dataset]} (accuracy {data.accuracy:.1%})")
    print("Target coverage 90%. To pass: within 2 points on average, and SD of 3 points or less.\n")
    print(f"{'Strategy':<36}{'Labels':>7}{'Coverage':>10}{'SD':>7}{'Set size':>10}  Result")
    for name, result in results.items():
        labels = name.removeprefix("labels_") if name.startswith("labels_") else "0"
        print(
            f"{STRATEGY_NAMES[name]:<36}{labels:>7}{result['coverage']:>10.1%}"
            f"{result['sd'] * 100:>7.1f}{result['set_size']:>10.1f}"
            f"  {'pass' if result['passes'] else '-'}"
        )


def reproduce_all(folder: Path, output: Path) -> None:
    from conformallab.charts import draw_all

    output.mkdir(parents=True, exist_ok=True)
    results = {}
    for model in MODELS:
        print(f"Running {MODELS[model]}...")
        results[model] = experiments.run_all(load_model(model, folder))
        path = output / f"{model}.json"
        path.write_text(json.dumps(results[model], indent=2) + "\n", encoding="utf-8")
    draw_all(results, Path("docs/images"))
    print(f"Results written to {output}/, charts to docs/images/")
