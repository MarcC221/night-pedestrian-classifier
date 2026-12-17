"""Authors: Marc Chehwan, Joseph AbdelKarim"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader

from .crops import covered_fraction
from .dataset import CropDataset
from .llvip import read_boxes, scene_of
from .models import load_model


def find_mistakes(model, dataset):
    """The wrong answers of a model, the ones it was most sure about first.

    Returns a list of dictionaries: position (in the data set), label, answer, sure.
    sure is the probability the model gave to its own answer, from 0.5 to 1.
    """
    model.eval()
    scores = []
    with torch.no_grad():
        for visible, thermal, labels in DataLoader(dataset, batch_size=256):
            scores.append(model.forward(visible, thermal))
    scores = torch.cat(scores)
    chance_of_pedestrian = torch.sigmoid(scores)
    answers = (scores >= 0).long()
    labels = dataset.get_labels()
    order = []
    for i in (answers != labels).nonzero().flatten().tolist():
        sure = chance_of_pedestrian[i].item()
        if answers[i].item() == 0:
            sure = 1 - sure
        order.append((sure, i))
    order.sort(reverse=True)
    mistakes = []
    for sure, i in order:
        mistakes.append({"position": i, "label": labels[i].item(), "answer": answers[i].item(), "sure": sure})
    return mistakes


def share_of_person(box, people, margin):
    """The largest share of an annotated pedestrian inside the crop as it was really cut.

    A crop is its box plus a margin on each side (configs/data.json), so it shows a little
    more than the box itself.
    """
    x1, y1, x2, y2 = box
    margin_x = margin * (x2 - x1)
    margin_y = margin * (y2 - y1)
    cut = (x1 - margin_x, y1 - margin_y, x2 + margin_x, y2 + margin_y)
    return covered_fraction(cut, torch.tensor(people, dtype=torch.float)).max().item()


def mistakes_table(mistakes, dataset, llvip_folder, margin):
    """A markdown table of the mistakes, with one fact per crop to help group them."""
    kinds = dataset.get_kinds()
    image_ids = dataset.get_image_ids()
    boxes = dataset.get_boxes()
    lines = ["| # | image | scene | the crop is | the model said | sure | to help group it |",
             "|---:|---|---|---|---|---:|---|"]
    for number, mistake in enumerate(mistakes):
        i = mistake["position"]
        x1, y1, x2, y2 = boxes[i]
        if mistake["answer"] == 1:
            said = "pedestrian"
        else:
            said = "background"
        if mistake["label"] == 1:
            fact = f"a pedestrian {y2 - y1} px tall"
        else:
            people = read_boxes(Path(llvip_folder) / "Annotations" / f"{image_ids[i]}.xml")
            fact = f"{100 * share_of_person(boxes[i], people, margin):.0f} % of a pedestrian inside the crop"
        lines.append(f"| {number + 1} | {image_ids[i]} | {scene_of(image_ids[i])} | {kinds[i]} | {said} "
                     f"| {100 * mistake['sure']:.0f} % | {fact} |")
    return "\n".join(lines)


def plot_mistakes(mistakes, dataset, path, count):
    """The first count mistakes: the visible crop above the thermal crop, and what the model said."""
    shown = mistakes[:count]
    kinds = dataset.get_kinds()
    fig, axes = plt.subplots(2, len(shown), squeeze=False)
    fig.set_size_inches(1.5 * len(shown), 5)
    for column, mistake in enumerate(shown):
        visible, thermal, label = dataset[mistake["position"]]
        axes[0, column].imshow(visible.permute(1, 2, 0).numpy())
        axes[1, column].imshow(thermal[0].numpy(), cmap="gray")
        if mistake["answer"] == 1:
            said = "pedestrian"
        else:
            said = "background"
        axes[0, column].set_title(f"{column + 1}. {kinds[mistake['position']]}\nsaid {said}\n"
                                  f"{100 * mistake['sure']:.0f} % sure", fontsize=8)
    for ax in axes.flatten():
        ax.set_xticks([])
        ax.set_yticks([])
    axes[0, 0].set_ylabel("visible")
    axes[1, 0].set_ylabel("thermal")
    fig.suptitle("The mistakes the model was most sure about", fontsize=10, y=1.08)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def look_closer(settings):
    """Find the mistakes of a trained model, then write their table and their picture (C7)."""
    assert Path(settings["model_file"]).exists(), f"{settings['model_file']} not found: train the model first"
    with open(settings["data_file"], "r", encoding="utf-8") as fp:
        margin = json.load(fp)["margin"]
    model = load_model(settings["model_file"])
    dataset = CropDataset(settings["crops_file"])
    mistakes = find_mistakes(model, dataset)
    folder = Path(settings["results_folder"])
    folder.mkdir(parents=True, exist_ok=True)
    text = (f"# Look closer: the mistakes of {model.get_name()}\n\n"
            f"Model: `{settings['model_file']}`. Crops: `{settings['crops_file']}`, {len(dataset)} crop pairs. "
            f"{len(mistakes)} wrong answers, the ones the model was most sure about first.\n\n"
            + mistakes_table(mistakes, dataset, settings["llvip_folder"], margin) + "\n")
    with open(folder / "mistakes.md", "w", encoding="utf-8") as fp:
        fp.write(text)
    if len(mistakes) > 0:
        plot_mistakes(mistakes, dataset, folder / "mistakes.png", settings["count"])
    print(f"{len(mistakes)} wrong answers out of {len(dataset)} crop pairs, written to {folder}")
