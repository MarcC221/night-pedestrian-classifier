"""Authors: Marc Chehwan, Joseph AbdelKarim"""
from pathlib import Path

import torch
from torch.utils.data import Dataset


def mean_and_std(images):
    """The mean and standard deviation of each channel of uint8 images (N, C, H, W).

    The pixels are first scaled to [0, 1]. Returns two tensors of shape (C,).
    """
    total = torch.zeros(images.shape[1], dtype=torch.double)
    squares = torch.zeros(images.shape[1], dtype=torch.double)
    for chunk in images.split(1000):
        pixels = chunk.double() / 255
        total += pixels.sum(dim=(0, 2, 3))
        squares += (pixels ** 2).sum(dim=(0, 2, 3))
    count = images.shape[0] * images.shape[2] * images.shape[3]
    mean = total / count
    std = (squares / count - mean ** 2).sqrt()
    return mean.float(), std.float()


class CropDataset(Dataset):
    """The crop pairs of one split.

    dataset[i] gives (visible, thermal, label) for crop pair number i:
        visible (3, H, W) and thermal (1, H, W), pixels in [0, 1];
        label 1 = pedestrian, 0 = background.
    The crops are always given back clean: the Evaluator damages them later.
    """

    def __init__(self, crops_file, limit=None):
        """limit: keep only this many crop pairs, spread over the file (for quick checks)."""
        assert Path(crops_file).exists(), f"{crops_file} not found: run  python prepare_data.py configs/data.json"
        data = torch.load(crops_file)
        keep = torch.arange(len(data["label"]))
        if limit is not None and limit < len(keep):
            keep = keep[::len(keep) // limit][:limit]
        self.__visible = data["visible"][keep]
        self.__thermal = data["thermal"][keep]
        self.__labels = data["label"][keep]
        self.__kinds = [data["kind"][i] for i in keep.tolist()]
        self.__image_ids = [data["image_id"][i] for i in keep.tolist()]
        self.__boxes = [data["box"][i] for i in keep.tolist()]

    def __len__(self):
        """len(dataset): the number of crop pairs. PyTorch needs it."""
        return len(self.__labels)

    def __getitem__(self, i):
        """dataset[i]: crop pair number i. PyTorch needs it."""
        visible = self.__visible[i].float() / 255
        thermal = self.__thermal[i].float() / 255
        return visible, thermal, self.__labels[i]

    def channel_statistics(self):
        """Mean and std of each channel. Call it on the training set only."""
        visible_mean, visible_std = mean_and_std(self.__visible)
        thermal_mean, thermal_std = mean_and_std(self.__thermal)
        return {"visible_mean": visible_mean, "visible_std": visible_std,
                "thermal_mean": thermal_mean, "thermal_std": thermal_std}

    def get_labels(self):
        return self.__labels.clone()

    def get_kinds(self):
        return list(self.__kinds)

    def get_image_ids(self):
        return list(self.__image_ids)

    def get_boxes(self):
        return list(self.__boxes)
