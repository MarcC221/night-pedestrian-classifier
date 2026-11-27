"""Authors: Marc Chehwan, Joseph AbdelKarim"""
from abc import ABC, abstractmethod

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader


class Degradation(ABC):
    """One way of damaging the visible crops, at one level."""

    def __init__(self, name, level):
        self.__name = name
        self.__level = level

    def get_name(self):
        return self.__name

    def get_level(self):
        return self.__level

    @abstractmethod
    def change(self, visible):
        """The damaged batch. Each kind of degradation writes its own."""

    def apply(self, visible):
        """Damage a batch of visible crops. The pixels are kept in [0, 1]."""
        return self.change(visible).clamp(0, 1)


class Clean(Degradation):
    """No damage: the reference."""

    def __init__(self):
        Degradation.__init__(self, "clean", 0)

    def change(self, visible):
        return visible


class Darkness(Degradation):
    """Less light: every pixel is multiplied by the factor (0.1 = ten times darker)."""

    def __init__(self, factor):
        Degradation.__init__(self, "dark", factor)

    def change(self, visible):
        return visible * self.get_level()


class Blur(Degradation):
    """Out of focus: each pixel becomes the average of the size x size square around it.

    This is a convolution with a kernel of equal weights that add up to 1.
    """

    def __init__(self, size):
        assert size % 2 == 1, "the blur size must be odd, so that the square has a centre"
        Degradation.__init__(self, "blur", size)

    def change(self, visible):
        size = self.get_level()
        kernel = torch.ones(3, 1, size, size).to(visible.device) / (size * size)
        padded = F.pad(visible, [size // 2] * 4, mode="reflect")
        return F.conv2d(padded, kernel, groups=3)


class Noise(Degradation):
    """Sensor noise: random numbers, with standard deviation sigma, are added to every pixel."""

    def __init__(self, sigma):
        Degradation.__init__(self, "noise", sigma)

    def change(self, visible):
        return visible + self.get_level() * torch.randn_like(visible)


def make_degradations(levels):
    """The degradations of the protocol: clean first, then each kind at each level.

    levels: {"dark": [0.5, 0.25, 0.1], "blur": [3, 5, 9], "noise": [0.05, 0.1, 0.2]}
    """
    degradations = [Clean()]
    for factor in levels["dark"]:
        degradations.append(Darkness(factor))
    for size in levels["blur"]:
        degradations.append(Blur(size))
    for sigma in levels["noise"]:
        degradations.append(Noise(sigma))
    return degradations


def binary_metrics(predictions, labels):
    """The four cases and the metrics, in a dictionary.

    predictions, labels: (N,) tensors of 0 and 1.
    Balanced accuracy = (recall + specificity) / 2 is our main metric.
    """
    said_pedestrian = predictions.bool()
    is_pedestrian = labels.bool()
    tp = (said_pedestrian & is_pedestrian).sum().item()
    fn = (~said_pedestrian & is_pedestrian).sum().item()
    tn = (~said_pedestrian & ~is_pedestrian).sum().item()
    fp = (said_pedestrian & ~is_pedestrian).sum().item()
    recall = tp / max(tp + fn, 1)
    specificity = tn / max(tn + fp, 1)
    precision = tp / max(tp + fp, 1)
    return {
        "tp": tp, "fn": fn, "tn": tn, "fp": fp,
        "recall": recall,
        "specificity": specificity,
        "precision": precision,
        "balanced_accuracy": (recall + specificity) / 2,
        "f1": 2 * tp / max(2 * tp + fp + fn, 1),
        "accuracy": (tp + tn) / max(tp + tn + fp + fn, 1),
    }


def accuracy_by_kind(predictions, labels, kinds):
    """Dictionary kind of crop -> share of correct answers on the crops of that kind."""
    correct = predictions.bool() == labels.bool()
    result = {}
    for kind in ["pedestrian", "near", "warm", "random"]:
        mask = torch.tensor([k == kind for k in kinds])
        if mask.any():
            result[kind] = correct[mask].float().mean().item()
    return result


class Evaluator:
    """Runs any model on a data set, after damaging the visible crops.

    It never asks which model it holds: it only calls model.predict.
    """

    def __init__(self, seed):
        self.__seed = seed
        self.__device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def evaluate(self, model, dataset, degradation):
        """One row of results, as a dictionary."""
        torch.manual_seed(self.__seed)
        model.to(self.__device)
        model.eval()
        predictions = []
        for visible, thermal, labels in DataLoader(dataset, batch_size=256):
            visible = degradation.apply(visible.to(self.__device))
            thermal = thermal.to(self.__device)
            predictions.append(model.predict(visible, thermal).cpu())
        predictions = torch.cat(predictions)
        labels = dataset.get_labels()
        row = binary_metrics(predictions, labels)
        row["model"] = model.get_name()
        row["degradation"] = degradation.get_name()
        row["level"] = degradation.get_level()
        row["accuracy_by_kind"] = accuracy_by_kind(predictions, labels, dataset.get_kinds())
        return row
