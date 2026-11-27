"""Authors: Marc Chehwan, Joseph AbdelKarim"""
from abc import ABC, abstractmethod

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision.models import ResNet18_Weights, resnet18


class PedestrianModel(nn.Module, ABC):
    """Base class of the baselines and of the networks.

    It is also an nn.Module, PyTorch's base class for models, so that every model is
    moved to the GPU and saved in the same way.
    """

    def __init__(self, name):
        nn.Module.__init__(self)
        self.__name = name

    def get_name(self):
        return self.__name

    @abstractmethod
    def fit(self, train_set, val_set, trainer):
        """Learn from the training crops. Returns a dictionary that says what happened."""

    @abstractmethod
    def forward(self, visible, thermal):
        """One score per crop, (N,). A score >= 0 means "pedestrian"."""

    @abstractmethod
    def get_settings(self):
        """The dictionary that build_model needs to build this model again."""

    def predict(self, visible, thermal):
        """The decision for each crop, (N,): 1 = pedestrian, 0 = background."""
        with torch.no_grad():
            scores = self.forward(visible, thermal)
        return (scores >= 0).long()

    def save(self, path):
        """Save the settings and what the model learned in one file."""
        torch.save({"settings": self.get_settings(), "weights": self.state_dict()}, path)


class MajorityBaseline(PedestrianModel):
    """Always gives the most common answer of the training set. It never looks at the crops."""

    def __init__(self, answer=1):
        PedestrianModel.__init__(self, "majority")
        self.__answer = answer

    def fit(self, train_set, val_set, trainer):
        labels = train_set.get_labels()
        pedestrians = labels.sum().item()
        backgrounds = len(labels) - pedestrians
        self.__answer = 1 if pedestrians >= backgrounds else 0
        return {"pedestrians": pedestrians, "backgrounds": backgrounds, "answer": self.__answer}

    def forward(self, visible, thermal):
        score = 1.0 if self.__answer == 1 else -1.0
        return torch.full((len(thermal),), score).to(thermal.device)

    def get_settings(self):
        return {"type": self.get_name(), "answer": self.__answer}


class HeatRuleBaseline(PedestrianModel):
    """The heat rule: a crop that is warm enough is a pedestrian.

    The heat of a crop is the mean of its thermal pixels. fit tries 101 thresholds
    between 0 and 1 and keeps the one with the best balanced accuracy on the training crops.
    """

    def __init__(self, threshold=0.5):
        PedestrianModel.__init__(self, "heat_rule")
        self.__threshold = threshold

    def get_threshold(self):
        return self.__threshold

    def heat(self, thermal):
        """One number per crop: thermal (N, 1, H, W) -> (N,), the mean over channel, rows and columns."""
        return thermal.mean(dim=(1, 2, 3))

    def fit(self, train_set, val_set, trainer):
        heats = []
        for visible, thermal, labels in DataLoader(train_set, batch_size=512):
            heats.append(self.heat(thermal))
        heats = torch.cat(heats)
        is_pedestrian = train_set.get_labels().bool()
        thresholds = torch.linspace(0, 1, 101)
        says_pedestrian = heats[None, :] >= thresholds[:, None]
        found = (says_pedestrian & is_pedestrian).sum(dim=1)
        rejected = (~says_pedestrian & ~is_pedestrian).sum(dim=1)
        balanced_accuracy = (found / is_pedestrian.sum() + rejected / (~is_pedestrian).sum()) / 2
        best = balanced_accuracy.argmax().item()
        self.__threshold = round(thresholds[best].item(), 2)
        return {"threshold": self.__threshold, "train_balanced_accuracy": balanced_accuracy[best].item()}

    def forward(self, visible, thermal):
        return self.heat(thermal) - self.__threshold

    def get_settings(self):
        return {"type": self.get_name(), "threshold": self.__threshold}


def make_branch(channels, pretrained):
    """ResNet-18 without its last layer: images (N, channels, H, W) -> features (N, 512).

    ResNet-18 was made for 3 channels. Its first layer has 64 filters, each with one
    7 x 7 slice per colour: weight (64, 3, 7, 7). For other inputs we build a new first layer:
      1 channel (thermal):     the three colour slices of each filter are added together;
      4 channels (early fusion): the three are kept, and a fourth (their average) is added.
    """
    if pretrained:
        network = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    else:
        network = resnet18()
    if channels != 3:
        colour_filters = network.conv1.weight.detach()
        if channels == 1:
            filters = colour_filters.sum(dim=1, keepdim=True)
        else:
            thermal_filter = colour_filters.mean(dim=1, keepdim=True)
            filters = torch.cat([colour_filters, thermal_filter], dim=1)
        network.conv1 = nn.Conv2d(channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
        network.conv1.weight = nn.Parameter(filters)
    network.fc = nn.Identity()
    return network


class PedestrianNetwork(PedestrianModel):
    """What the four networks share: the normalisation, and training by a Trainer."""

    def __init__(self, name):
        PedestrianModel.__init__(self, name)
        self.register_buffer("visible_mean", torch.zeros(1, 3, 1, 1))
        self.register_buffer("visible_std", torch.ones(1, 3, 1, 1))
        self.register_buffer("thermal_mean", torch.zeros(1, 1, 1, 1))
        self.register_buffer("thermal_std", torch.ones(1, 1, 1, 1))

    def fit(self, train_set, val_set, trainer):
        statistics = train_set.channel_statistics()
        self.visible_mean = statistics["visible_mean"].view(1, 3, 1, 1)
        self.visible_std = statistics["visible_std"].view(1, 3, 1, 1)
        self.thermal_mean = statistics["thermal_mean"].view(1, 1, 1, 1)
        self.thermal_std = statistics["thermal_std"].view(1, 1, 1, 1)
        return trainer.train(self, train_set, val_set)

    def normalise(self, visible, thermal):
        """(x - mean) / std for every channel, by broadcasting."""
        visible = (visible - self.visible_mean) / self.visible_std
        thermal = (thermal - self.thermal_mean) / self.thermal_std
        return visible, thermal

    def get_settings(self):
        return {"type": self.get_name(), "pretrained": False}


class VisibleNet(PedestrianNetwork):
    """Looks at the visible crop only."""

    def __init__(self, pretrained=True):
        PedestrianNetwork.__init__(self, "visible")
        self.__branch = make_branch(3, pretrained)
        self.__head = nn.Linear(512, 1)

    def forward(self, visible, thermal):
        visible, thermal = self.normalise(visible, thermal)
        features = self.__branch(visible)
        return self.__head(features).squeeze(1)


class ThermalNet(PedestrianNetwork):
    """Looks at the thermal crop only."""

    def __init__(self, pretrained=True):
        PedestrianNetwork.__init__(self, "thermal")
        self.__branch = make_branch(1, pretrained)
        self.__head = nn.Linear(512, 1)

    def forward(self, visible, thermal):
        visible, thermal = self.normalise(visible, thermal)
        features = self.__branch(thermal)
        return self.__head(features).squeeze(1)


class EarlyFusionNet(PedestrianNetwork):
    """Early fusion: the two crops are stacked into one 4-channel image, then one branch."""

    def __init__(self, pretrained=True):
        PedestrianNetwork.__init__(self, "early_fusion")
        self.__branch = make_branch(4, pretrained)
        self.__head = nn.Linear(512, 1)

    def forward(self, visible, thermal):
        visible, thermal = self.normalise(visible, thermal)
        stacked = torch.cat([visible, thermal], dim=1)
        features = self.__branch(stacked)
        return self.__head(features).squeeze(1)


class LateFusionNet(PedestrianNetwork):
    """Late fusion: one branch per kind of image, joined at the end by the fusion layers."""

    def __init__(self, pretrained=True, hidden=128, dropout=0.2):
        PedestrianNetwork.__init__(self, "late_fusion")
        self.__hidden = hidden
        self.__dropout = dropout
        self.__visible_branch = make_branch(3, pretrained)
        self.__thermal_branch = make_branch(1, pretrained)
        self.__fusion = nn.Sequential(
            nn.Linear(1024, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, visible, thermal):
        visible, thermal = self.normalise(visible, thermal)
        visible_features = self.__visible_branch(visible)
        thermal_features = self.__thermal_branch(thermal)
        joined = torch.cat([visible_features, thermal_features], dim=1)
        return self.__fusion(joined).squeeze(1)

    def get_settings(self):
        settings = PedestrianNetwork.get_settings(self)
        settings["hidden"] = self.__hidden
        settings["dropout"] = self.__dropout
        return settings


def build_model(settings):
    """A new model, from its settings."""
    kind = settings["type"]
    pretrained = settings.get("pretrained", True)
    if kind == "majority":
        return MajorityBaseline(settings.get("answer", 1))
    if kind == "heat_rule":
        return HeatRuleBaseline(settings.get("threshold", 0.5))
    if kind == "visible":
        return VisibleNet(pretrained)
    if kind == "thermal":
        return ThermalNet(pretrained)
    if kind == "early_fusion":
        return EarlyFusionNet(pretrained)
    if kind == "late_fusion":
        return LateFusionNet(pretrained, settings.get("hidden", 128), settings.get("dropout", 0.2))
    assert False, f"unknown model type: {kind}"


def load_model(path):
    """A model saved with model.save(path), ready to answer, on the CPU."""
    saved = torch.load(path, map_location="cpu")
    model = build_model(saved["settings"])
    model.load_state_dict(saved["weights"])
    model.eval()
    return model
