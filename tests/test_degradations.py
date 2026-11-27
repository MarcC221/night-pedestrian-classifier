"""Authors: Marc Chehwan, Joseph AbdelKarim"""
import pytest
import torch

from seeing_dark.evaluation import Blur, Clean, Darkness, Degradation, Noise, make_degradations
from seeing_dark.evaluation import accuracy_by_kind, binary_metrics


def test_degradation_is_abstract():
    with pytest.raises(TypeError):
        Degradation("nothing", 0)


def test_every_degradation_keeps_the_shape_and_the_range():
    torch.manual_seed(0)
    crops = torch.rand(4, 3, 32, 16)
    for degradation in make_degradations({"dark": [0.5, 0.1], "blur": [3, 9], "noise": [0.2]}):
        damaged = degradation.apply(crops)
        assert damaged.shape == crops.shape
        assert damaged.min() >= 0 and damaged.max() <= 1


def test_what_each_degradation_does():
    torch.manual_seed(0)
    crops = torch.rand(4, 3, 32, 16)
    assert torch.equal(Clean().apply(crops), crops)
    assert torch.allclose(Darkness(0.25).apply(crops), crops * 0.25)
    flat = torch.full((2, 3, 32, 16), 0.4)
    assert torch.allclose(Blur(5).apply(flat), flat)
    assert Blur(5).apply(crops).std() < crops.std()
    torch.manual_seed(7)
    first = Noise(0.1).apply(flat)
    torch.manual_seed(7)
    second = Noise(0.1).apply(flat)
    assert torch.equal(first, second)
    assert not torch.equal(first, flat)


def test_metrics_on_a_known_example():
    labels = torch.tensor([1, 1, 1, 1, 0, 0, 0, 0, 0, 0])
    predictions = torch.tensor([1, 1, 1, 0, 1, 0, 0, 0, 0, 0])
    metrics = binary_metrics(predictions, labels)
    assert (metrics["tp"], metrics["fn"], metrics["tn"], metrics["fp"]) == (3, 1, 5, 1)
    assert metrics["recall"] == pytest.approx(3 / 4)
    assert metrics["specificity"] == pytest.approx(5 / 6)
    assert metrics["balanced_accuracy"] == pytest.approx((3 / 4 + 5 / 6) / 2)
    assert metrics["f1"] == pytest.approx(6 / 8)
    always_pedestrian = binary_metrics(torch.ones(10), labels)
    assert always_pedestrian["balanced_accuracy"] == 0.5


def test_accuracy_by_kind():
    labels = torch.tensor([1, 1, 0, 0, 0])
    predictions = torch.tensor([1, 0, 0, 1, 1])
    kinds = ["pedestrian", "pedestrian", "near", "warm", "warm"]
    assert accuracy_by_kind(predictions, labels, kinds) == {"pedestrian": 0.5, "near": 1.0, "warm": 0.0}
