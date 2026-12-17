"""Authors: Marc Chehwan, Joseph AbdelKarim"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import torch

sys.path.insert(0, ".")
from seeing_dark.crops import cut_crops, load_image
from seeing_dark.evaluation import Darkness
from seeing_dark.models import load_model

MODEL_FILE = "checkpoints/first_networks/late_fusion_seed0.pt"
RELEASES = "https://github.com/MarcC221/night-pedestrian-classifier/releases"
HOW_TO_USE = "python demo/demo.py VISIBLE.jpg THERMAL.jpg x1 y1 x2 y2 [darkness]"


def read_arguments(arguments):
    """The two image files, the box (x1, y1, x2, y2) and the darkness factor (1 = no change)."""
    assert len(arguments) >= 7, f"use: {HOW_TO_USE}"
    box = (int(arguments[3]), int(arguments[4]), int(arguments[5]), int(arguments[6]))
    assert box[2] > box[0] and box[3] > box[1], "the box must be x1 y1 x2 y2, with x2 > x1 and y2 > y1"
    darkness = 1.0
    if len(arguments) > 7:
        darkness = float(arguments[7])
    return arguments[1], arguments[2], box, darkness


def cut_pair(visible_image, thermal_image, box):
    """The two crops of the box, cut exactly as for training: (1, C, 128, 64), pixels in [0, 1]."""
    with open("configs/data.json", "r", encoding="utf-8") as fp:
        settings = json.load(fp)
    visible = cut_crops(visible_image, [box], settings).float() / 255
    thermal = cut_crops(thermal_image, [box], settings).float() / 255
    return visible, thermal


def ask_model(model, visible, thermal):
    """The answer (True = pedestrian) and how sure the model is, from 0.5 to 1."""
    with torch.no_grad():
        chance = torch.sigmoid(model.forward(visible, thermal)).item()
    if chance >= 0.5:
        return True, chance
    return False, 1 - chance


def show_answer(photo, box, visible, thermal, is_pedestrian, sure, darkness):
    """One window: the photo with the box, the two crops, and the answer in big letters."""
    fig, axes = plt.subplots(1, 3, width_ratios=[3, 1, 1])
    fig.set_size_inches(11, 4)
    x1, y1, x2, y2 = box
    axes[0].imshow(photo.permute(1, 2, 0).numpy())
    axes[0].plot([x1, x2, x2, x1, x1], [y1, y1, y2, y2, y1], color="yellow", linewidth=2)
    axes[0].set_title("the photo")
    axes[1].imshow(visible[0].permute(1, 2, 0).numpy())
    if darkness == 1:
        axes[1].set_title("visible")
    else:
        axes[1].set_title(f"visible x {darkness:g}")
    axes[2].imshow(thermal[0, 0].numpy(), cmap="gray")
    axes[2].set_title("thermal")
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    if is_pedestrian:
        fig.suptitle(f"Pedestrian ({100 * sure:.0f} % sure)", fontsize=22, color="#1baf7a", y=1.08)
    else:
        fig.suptitle(f"No pedestrian ({100 * sure:.0f} % sure)", fontsize=22, color="#898781", y=1.08)
    fig.savefig("demo/answer.png", dpi=100, bbox_inches="tight")
    plt.show()


def run(arguments):
    """Read the arguments, cut the two crops, ask the late-fusion network, show its answer."""
    visible_file, thermal_file, box, darkness = read_arguments(arguments)
    assert Path(MODEL_FILE).exists(), f"{MODEL_FILE} not found: download it from {RELEASES}"
    model = load_model(MODEL_FILE)
    visible_image = load_image(visible_file, 3)
    thermal_image = load_image(thermal_file, 1)
    visible, thermal = cut_pair(visible_image, thermal_image, box)
    visible = Darkness(darkness).apply(visible)
    photo = Darkness(darkness).apply(visible_image.float() / 255)
    is_pedestrian, sure = ask_model(model, visible, thermal)
    if is_pedestrian:
        print(f"pedestrian ({100 * sure:.1f} % sure)")
    else:
        print(f"no pedestrian ({100 * sure:.1f} % sure)")
    show_answer(photo, box, visible, thermal, is_pedestrian, sure, darkness)


run(sys.argv)
