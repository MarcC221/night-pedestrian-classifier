"""Authors: Marc Chehwan, Joseph AbdelKarim"""
from pathlib import Path

import pytest

from fake_llvip import make_fake_llvip
from seeing_dark.prepare import prepare_data, read_settings

PROJECT = Path(__file__).parent.parent


@pytest.fixture(scope="session")
def fake_llvip(tmp_path_factory):
    """The path of a fake LLVIP folder, built once for all the tests."""
    return make_fake_llvip(tmp_path_factory.mktemp("llvip") / "LLVIP")


@pytest.fixture(scope="session")
def data_settings(fake_llvip, tmp_path_factory):
    """The settings of configs/data.json, pointed at the fake LLVIP, with small crops."""
    folder = tmp_path_factory.mktemp("prepared")
    settings = read_settings(PROJECT / "configs" / "data.json")
    settings["llvip_folder"] = str(fake_llvip)
    settings["crops_folder"] = str(folder / "processed")
    settings["figures_folder"] = str(folder / "figures")
    settings["frame_step"] = 1
    settings["min_height"] = 20
    settings["crop_height"] = 32
    settings["crop_width"] = 16
    return settings


@pytest.fixture(scope="session")
def crops_folder(data_settings):
    """The folder of the crops cut from the fake LLVIP by the real data preparation (run once)."""
    prepare_data(data_settings)
    return Path(data_settings["crops_folder"])


@pytest.fixture()
def experiment(tmp_path, crops_folder):
    """A tiny experiment on the fake crops: every model, one seed, two epochs, no download."""
    return {
        "name": "test",
        "crops_folder": str(crops_folder),
        "results_folder": str(tmp_path / "results"),
        "checkpoint_folder": str(tmp_path / "checkpoints"),
        "protocol": {"metric": "balanced_accuracy",
                     "degradations": {"dark": [0.5, 0.1], "blur": [3], "noise": [0.1]}},
        "models": [{"type": "majority"}, {"type": "heat_rule"},
                   {"type": "visible", "pretrained": False}, {"type": "thermal", "pretrained": False},
                   {"type": "early_fusion", "pretrained": False},
                   {"type": "late_fusion", "pretrained": False, "hidden": 16}],
        "seeds": [0],
        "split": "val",
        "trainer": {"epochs": 2, "batch_size": 16, "learning_rate": 0.001, "weight_decay": 0.0, "flip": True},
    }
