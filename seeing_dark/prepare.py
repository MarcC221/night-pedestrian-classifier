"""Authors: Marc Chehwan, Joseph AbdelKarim"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from .crops import build_split, covered_fraction, iou
from .llvip import check_split, find_images, group_by_scene, read_annotations, save_split, split_scenes

SPLITS = ["train", "val", "test"]
SPLIT_COLOURS = {"train": "#2a78d6", "val": "#eb6834", "test": "#1baf7a"}
KIND_COLOURS = {"pedestrian": "#2a78d6", "near": "#eb6834", "warm": "#1baf7a", "random": "#eda100"}
KINDS = ["pedestrian", "near", "warm", "random"]


def read_settings(path):
    """Read a JSON file into a dictionary."""
    with open(path, "r", encoding="utf-8") as fp:
        return json.load(fp)


def prepare_data(settings):
    """LLVIP files -> scenes -> split -> crops -> counts and checks -> figures."""
    crops_folder = Path(settings["crops_folder"])
    figures_folder = Path(settings["figures_folder"])
    crops_folder.mkdir(parents=True, exist_ok=True)
    figures_folder.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(settings["seed"])

    print("[1/5] reading the annotations")
    boxes_of = read_annotations(settings["llvip_folder"])
    visible_paths = find_images(settings["llvip_folder"], "visible")
    thermal_paths = find_images(settings["llvip_folder"], "infrared")
    image_ids = [i for i in boxes_of if i in visible_paths and i in thermal_paths]
    scenes = group_by_scene(image_ids, settings["frame_step"])
    box_count = 0
    for image_id in image_ids:
        box_count += len(boxes_of[image_id])
    print(f"      {len(image_ids)} image pairs, {box_count} pedestrian boxes, {len(scenes)} scenes")

    print(f"[2/5] splitting the scenes with seed {settings['seed']}")
    split = split_scenes(scenes, settings["train_share"], settings["val_share"], settings["seed"])
    check_split(split, scenes)
    images_of_split = {}
    for name in SPLITS:
        images_of_split[name] = []
        for scene in split[name]:
            images_of_split[name] += scenes[scene]
        print(f"      {name}: scenes {split[name]}, {len(images_of_split[name])} image pairs")
    save_split(split, images_of_split, settings["seed"], crops_folder / "splits.json")

    print("[3/5] cutting the crops")
    crops = {}
    for name in SPLITS:
        print(f"   {name}")
        crops[name] = build_split(images_of_split[name], boxes_of, visible_paths, thermal_paths, settings)
        torch.save(crops[name], crops_folder / f"crops_{name}.pt")

    print("[4/5] counting and checking")
    text = count_table(split, images_of_split, crops) + "\n\n" + check_crops(crops, boxes_of, settings)
    with open(figures_folder / "data_stats.md", "w", encoding="utf-8") as fp:
        fp.write(text + "\n")
    print(text)

    print("[5/5] drawing the figures")
    plot_scenes(split, scenes, figures_folder / "fig1_scenes.png")
    plot_heat_by_kind(crops["train"], figures_folder / "fig2_heat_by_kind.png")
    plot_sample_crops(crops["train"], figures_folder / "fig3_sample_crops.png")
    print(f"      in {figures_folder}")


def count_kinds(kinds):
    """Dictionary kind -> number of crops of that kind."""
    counts = {"pedestrian": 0, "near": 0, "warm": 0, "random": 0}
    for kind in kinds:
        counts[kind] += 1
    return counts


def count_table(split, images_of_split, crops):
    """A markdown table: the scenes, image pairs and crops of each split."""
    lines = ["| split | scenes | image pairs | pedestrian crops | background crops | near | warm | random |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name in SPLITS:
        counts = count_kinds(crops[name]["kind"])
        background = counts["near"] + counts["warm"] + counts["random"]
        lines.append(f"| {name} | {len(split[name])} | {len(images_of_split[name])} | {counts['pedestrian']}"
                     f" | {background} | {counts['near']} | {counts['warm']} | {counts['random']} |")
    return "\n".join(lines)


def check_crops(crops, boxes_of, settings):
    """Check the finished crops once more, and say what was checked, as text.

    No image may be in two splits (checked with a set), and no background crop may
    overlap a pedestrian more than the rule allows.
    """
    seen = set()
    for name in SPLITS:
        for image_id in set(crops[name]["image_id"]):
            assert image_id not in seen, f"image {image_id} is in two splits"
            seen.add(image_id)
    worst_iou = 0.0
    worst_covered = 0.0
    for name in SPLITS:
        data = crops[name]
        for i in range(len(data["kind"])):
            if data["kind"][i] != "pedestrian":
                people = torch.tensor(boxes_of[data["image_id"][i]], dtype=torch.float)
                worst_iou = max(worst_iou, iou(data["box"][i], people).max().item())
                worst_covered = max(worst_covered, covered_fraction(data["box"][i], people).max().item())
    assert worst_iou < settings["max_iou"] and worst_covered < settings["max_covered"]
    return (f"No scene and no image in two splits (checked with sets).\n"
            f"Highest IoU between a background crop and a pedestrian: {worst_iou:.5f} "
            f"(rule: below {settings['max_iou']}).\n"
            f"Largest share of a pedestrian inside a background crop: {worst_covered:.5f} "
            f"(rule: below {settings['max_covered']}).")


def save(fig, path):
    """Save a figure into an image file and free its memory."""
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_scenes(split, scenes, path):
    """Bar chart: the image pairs kept in each scene, coloured by split."""
    fig, ax = plt.subplots()
    fig.set_size_inches(10, 4)
    names = []
    for split_name in split:
        for scene in split[split_name]:
            label = None
            if scene == split[split_name][0]:
                label = f"{split_name}: {len(split[split_name])} scenes"
            ax.bar(len(names), len(scenes[scene]), color=SPLIT_COLOURS[split_name], label=label)
            names.append(scene)
    ax.set_xticks(range(len(names)), names)
    ax.set_xlabel("scene")
    ax.set_ylabel("image pairs kept")
    ax.set_title("Every scene is in exactly one split")
    ax.legend()
    save(fig, path)


def plot_heat_by_kind(crops, path):
    """Bar chart: the average heat of the crops of each kind (training split)."""
    heat = crops["thermal"].float().mean(dim=(1, 2, 3)) / 255
    averages = []
    for kind in KINDS:
        mask = torch.tensor([k == kind for k in crops["kind"]])
        averages.append(heat[mask].mean().item())
    fig, ax = plt.subplots()
    ax.bar(KINDS, averages, color=[KIND_COLOURS[kind] for kind in KINDS])
    ax.set_ylabel("average heat of the thermal crop (0 = cold, 1 = hot)")
    ax.set_title("Average heat of each kind of crop (training split)")
    save(fig, path)


def plot_sample_crops(crops, path, per_kind=6):
    """Six random crop pairs of each kind, visible next to thermal (training split)."""
    fig, axes = plt.subplots(len(KINDS), 2 * per_kind)
    fig.set_size_inches(2 * per_kind, 2.2 * len(KINDS))
    for row, kind in enumerate(KINDS):
        positions = [i for i in range(len(crops["kind"])) if crops["kind"][i] == kind]
        picked = torch.randperm(len(positions))[:per_kind]
        for column, p in enumerate(picked.tolist()):
            i = positions[p]
            axes[row, 2 * column].imshow(crops["visible"][i].permute(1, 2, 0).numpy())
            axes[row, 2 * column + 1].imshow(crops["thermal"][i, 0].numpy(), cmap="gray")
        axes[row, 0].set_ylabel(kind)
    for ax in axes.flatten():
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("Crop pairs of the training split: visible | thermal")
    save(fig, path)
