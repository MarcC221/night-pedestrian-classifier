"""Authors: Marc Chehwan, Joseph AbdelKarim"""
import pytest
import torch

from seeing_dark.dataset import CropDataset
from seeing_dark.models import HeatRuleBaseline, MajorityBaseline, PedestrianModel
from seeing_dark.models import build_model, load_model, make_branch

ALL_MODELS = [{"type": "majority"}, {"type": "heat_rule"},
              {"type": "visible", "pretrained": False}, {"type": "thermal", "pretrained": False},
              {"type": "early_fusion", "pretrained": False},
              {"type": "late_fusion", "pretrained": False, "hidden": 16}]


def small_batch():
    """6 random crop pairs: visible (6, 3, 32, 16) and thermal (6, 1, 32, 16)."""
    torch.manual_seed(0)
    return torch.rand(6, 3, 32, 16), torch.rand(6, 1, 32, 16)


def test_the_base_class_is_abstract():
    with pytest.raises(TypeError):
        PedestrianModel("nothing")


def test_every_model_is_used_the_same_way():
    """The same lines run a baseline and a network: nothing asks which model it is."""
    visible, thermal = small_batch()
    for settings in ALL_MODELS:
        model = build_model(settings)
        model.eval()
        assert isinstance(model, PedestrianModel)
        assert model.get_name() == settings["type"]
        assert model.forward(visible, thermal).shape == (6,)
        for decision in model.predict(visible, thermal).tolist():
            assert decision == 0 or decision == 1


def test_saved_and_loaded_models_give_the_same_answers(tmp_path):
    visible, thermal = small_batch()
    for settings in ALL_MODELS:
        model = build_model(settings)
        model.eval()
        model.save(tmp_path / "model.pt")
        loaded = load_model(tmp_path / "model.pt")
        assert type(loaded) == type(model)
        assert torch.allclose(loaded.forward(visible, thermal), model.forward(visible, thermal), atol=1e-6)


def test_branch_shapes_for_1_3_and_4_channels():
    for channels in [1, 3, 4]:
        branch = make_branch(channels, pretrained=False)
        branch.eval()
        assert branch.conv1.weight.shape == (64, channels, 7, 7)
        assert branch(torch.rand(2, channels, 32, 16)).shape == (2, 512)


def test_the_baselines_learn_from_the_training_crops(crops_folder):
    train = CropDataset(crops_folder / "crops_train.pt")
    majority = MajorityBaseline()
    told = majority.fit(train, train, None)
    visible, thermal = small_batch()
    assert majority.predict(visible, thermal).tolist() == [told["answer"]] * 6

    heat_rule = HeatRuleBaseline()
    told = heat_rule.fit(train, train, None)
    assert 0 < heat_rule.get_threshold() < 1
    assert told["train_balanced_accuracy"] > 0.6
    cold = torch.zeros(2, 1, 32, 16)
    hot = torch.ones(2, 1, 32, 16)
    assert heat_rule.predict(visible[:2], cold).tolist() == [0, 0]
    assert heat_rule.predict(visible[:2], hot).tolist() == [1, 1]
