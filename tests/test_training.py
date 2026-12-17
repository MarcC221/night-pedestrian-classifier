"""Authors: Marc Chehwan, Joseph AbdelKarim"""
import json
from pathlib import Path

import pytest

from seeing_dark.dataset import CropDataset
from seeing_dark.evaluation import Clean, Evaluator, Noise, make_degradations
from seeing_dark.experiment import check_experiment, run_experiment
from seeing_dark.mistakes import find_mistakes, look_closer
from seeing_dark.models import build_model, load_model
from seeing_dark.report import markdown_table, summarise
from seeing_dark.trainer import Trainer

TRAINER = {"epochs": 3, "batch_size": 16, "learning_rate": 0.001, "weight_decay": 0.0, "flip": True}


def test_crop_dataset(crops_folder):
    train = CropDataset(crops_folder / "crops_train.pt")
    visible, thermal, label = train[0]
    assert visible.shape == (3, 32, 16) and thermal.shape == (1, 32, 16)
    assert 0 <= visible.min() and visible.max() <= 1
    assert label.item() == 0 or label.item() == 1
    statistics = train.channel_statistics()
    assert statistics["visible_mean"].shape == (3,)
    assert statistics["thermal_std"].shape == (1,)
    assert len(CropDataset(crops_folder / "crops_train.pt", limit=10)) == 10
    labels = train.get_labels()
    labels[:] = 5
    assert train.get_labels().max() <= 1


def test_trainer_checks_every_epoch_and_keeps_the_best_one(crops_folder, tmp_path):
    train = CropDataset(crops_folder / "crops_train.pt")
    val = CropDataset(crops_folder / "crops_val.pt")
    trainer = Trainer(TRAINER, 0, tmp_path)
    model = build_model({"type": "thermal", "pretrained": False})
    history = model.fit(train, val, trainer)
    assert history["epoch"] == [1, 2, 3]
    assert len(history["val_balanced_accuracy"]) == 3
    assert history["best_val_balanced_accuracy"] == max(history["val_balanced_accuracy"])
    assert trainer.checkpoint_file(model).exists()
    best = history["best_val_balanced_accuracy"]
    assert Evaluator(0).evaluate(model, val, Clean())["balanced_accuracy"] == pytest.approx(best)
    loaded = load_model(trainer.checkpoint_file(model))
    assert Evaluator(0).evaluate(loaded, val, Clean())["balanced_accuracy"] == pytest.approx(best)


def test_the_evaluator_damages_the_visible_crops_only(crops_folder):
    val = CropDataset(crops_folder / "crops_val.pt")
    evaluator = Evaluator(0)
    heat_rule = build_model({"type": "heat_rule", "threshold": 0.5})
    scores = []
    for degradation in make_degradations({"dark": [0.1], "blur": [9], "noise": [0.2]}):
        scores.append(evaluator.evaluate(heat_rule, val, degradation)["balanced_accuracy"])
    assert scores == [scores[0]] * 4
    visible_net = build_model({"type": "visible", "pretrained": False})
    first = evaluator.evaluate(visible_net, val, Noise(0.2))
    second = evaluator.evaluate(visible_net, val, Noise(0.2))
    assert first == second


def test_results_are_grouped_over_the_seeds():
    rows = []
    for seed, value in [(0, 0.90), (1, 0.92), (2, 0.94)]:
        rows.append({"model": "thermal", "degradation": "clean", "level": 0, "seed": seed,
                     "balanced_accuracy": value})
    summary = summarise(rows, "balanced_accuracy")
    assert summary[("thermal", "clean", 0)]["mean"] == pytest.approx(0.92)
    assert summary[("thermal", "clean", 0)]["std"] == pytest.approx(0.02)
    assert "92.0 ± 2.0" in markdown_table(rows, "balanced_accuracy")


def test_a_whole_experiment(experiment):
    run_experiment(experiment)
    folder = Path(experiment["results_folder"])
    for name in ["results.json", "histories.json", "results.md", "loss_curves.png",
                 "comparison_balanced_accuracy.png"]:
        assert (folder / name).exists(), name
    for settings in experiment["models"]:
        assert (Path(experiment["checkpoint_folder"]) / f"{settings['type']}_seed0.pt").exists()


def test_the_test_split_is_locked(experiment):
    experiment["split"] = "test"
    with pytest.raises(AssertionError):
        check_experiment(experiment)
    experiment["final_test"] = True
    check_experiment(experiment)


def test_look_closer_finds_every_mistake(crops_folder, data_settings, tmp_path):
    val = CropDataset(crops_folder / "crops_val.pt")
    assert len(val.get_image_ids()) == len(val) and len(val.get_boxes()[0]) == 4
    majority = build_model({"type": "majority", "answer": 1})
    mistakes = find_mistakes(majority, val)
    assert len(mistakes) == (val.get_labels() == 0).sum().item()
    for mistake in mistakes:
        assert mistake["label"] == 0 and mistake["answer"] == 1
        assert 0.5 <= mistake["sure"] <= 1
    majority.save(tmp_path / "majority.pt")
    with open(tmp_path / "data.json", "w", encoding="utf-8") as fp:
        json.dump(data_settings, fp)
    look_closer({"model_file": str(tmp_path / "majority.pt"), "crops_file": str(crops_folder / "crops_val.pt"),
                 "llvip_folder": data_settings["llvip_folder"], "data_file": str(tmp_path / "data.json"),
                 "results_folder": str(tmp_path / "look_closer"), "count": 4})
    assert (tmp_path / "look_closer" / "mistakes.md").exists()
    assert (tmp_path / "look_closer" / "mistakes.png").exists()
