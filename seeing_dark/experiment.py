"""Authors: Marc Chehwan, Joseph AbdelKarim"""
import json
from pathlib import Path

import torch

from .dataset import CropDataset
from .evaluation import Evaluator, make_degradations
from .models import build_model
from .report import kind_table, markdown_table, plot_comparison, plot_loss_curves
from .trainer import Trainer


def read_experiment(path):
    """Read an experiment file, and the protocol file it points to, into one dictionary."""
    with open(path, "r", encoding="utf-8") as fp:
        experiment = json.load(fp)
    with open(experiment["protocol_file"], "r", encoding="utf-8") as fp:
        experiment["protocol"] = json.load(fp)
    check_experiment(experiment)
    return experiment


def check_experiment(experiment):
    """Stop the program if the experiment breaks one of our rules."""
    split = experiment["split"]
    assert split == "val" or split == "test", "the split must be val or test"
    if split == "test":
        assert experiment.get("final_test") is True, "add \"final_test\": true only for the final run"
    assert len(experiment["models"]) > 0, "an experiment needs at least one model"
    assert len(experiment["seeds"]) > 0, "an experiment needs at least one seed"


def run_experiment(experiment):
    """For every seed and every model: build it, fit it, measure it under every degradation.

    The same lines run a baseline and a network: they only use fit, save, get_name,
    and the Evaluator, which only uses predict.
    """
    crops_folder = Path(experiment["crops_folder"])
    train_set = CropDataset(crops_folder / "crops_train.pt", experiment.get("limit_train"))
    val_set = CropDataset(crops_folder / "crops_val.pt", experiment.get("limit_eval"))
    if experiment["split"] == "test":
        eval_set = CropDataset(crops_folder / "crops_test.pt", experiment.get("limit_eval"))
    else:
        eval_set = val_set
    degradations = make_degradations(experiment["protocol"]["degradations"])
    checkpoint_folder = Path(experiment["checkpoint_folder"])
    checkpoint_folder.mkdir(parents=True, exist_ok=True)
    print(f"experiment {experiment['name']}: {len(train_set)} training crops, measured on the "
          f"{experiment['split']} split ({len(eval_set)} crops) under {len(degradations)} conditions")

    rows = []
    histories = {}
    metric = experiment["protocol"]["metric"]
    for seed in experiment["seeds"]:
        trainer = Trainer(experiment["trainer"], seed, checkpoint_folder)
        evaluator = Evaluator(seed)
        for settings in experiment["models"]:
            torch.manual_seed(seed)
            model = build_model(settings)
            name = model.get_name()
            print(f"[{name} | seed {seed}] fit")
            if name not in histories:
                histories[name] = {}
            histories[name][str(seed)] = model.fit(train_set, val_set, trainer)
            model.save(trainer.checkpoint_file(model))
            for degradation in degradations:
                row = evaluator.evaluate(model, eval_set, degradation)
                row["seed"] = seed
                row["split"] = experiment["split"]
                rows.append(row)
            print(f"[{name} | seed {seed}] {metric} on clean {experiment['split']} crops: "
                  f"{100 * rows[-len(degradations)][metric]:.2f}%")
            model.to("cpu")
    save_results(experiment, rows, histories)


def save_results(experiment, rows, histories):
    """Write the rows, the histories, the tables and the two figures into the results folder."""
    folder = Path(experiment["results_folder"])
    folder.mkdir(parents=True, exist_ok=True)
    metric = experiment["protocol"]["metric"]
    with open(folder / "results.json", "w", encoding="utf-8") as fp:
        json.dump(rows, fp, indent=1)
    with open(folder / "histories.json", "w", encoding="utf-8") as fp:
        json.dump(histories, fp, indent=1)

    seeds = ", ".join([str(seed) for seed in experiment["seeds"]])
    lines = [
        f"# {experiment['name']}: results on the {experiment['split']} split",
        "",
        f"Seeds: {seeds}. Every number is a percentage (mean ± standard deviation when there are several seeds).",
        "The columns are the damage done to the visible crops; the thermal crops are never damaged.",
        "",
        f"## {metric} (our main metric)",
        "",
        markdown_table(rows, metric),
        "",
        "## F1",
        "",
        markdown_table(rows, "f1"),
        "",
        "## Clean crops: share of correct answers on each kind of crop",
        "",
        kind_table(rows),
        "",
    ]
    with open(folder / "results.md", "w", encoding="utf-8") as fp:
        fp.write("\n".join(lines))
    plot_loss_curves(histories, folder / "loss_curves.png")
    plot_comparison(rows, metric, folder / f"comparison_{metric}.png")
    print(f"results written to {folder}")
    print(markdown_table(rows, metric))
