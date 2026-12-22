"""Authors: Marc Chehwan, Joseph AbdelKarim"""
import json
from pathlib import Path

import pytest
import torch

from seeing_dark.crops import BackgroundFinder, covered_fraction, cut_crops, iou
from seeing_dark.llvip import check_split, group_by_scene, read_annotations, split_scenes

RULE = {"max_iou": 0.1, "max_covered": 0.25, "max_iou_between_negatives": 0.3, "attempts": 30}


def test_iou_and_covered_fraction():
    boxes = torch.tensor([[0.0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]])
    assert torch.allclose(iou((0, 0, 10, 10), boxes), torch.tensor([1.0, 1 / 3, 0.0]))
    small_person = torch.tensor([[10.0, 10, 30, 60]])
    big_box = (0, 0, 100, 250)
    assert iou(big_box, small_person).item() < 0.1
    assert covered_fraction(big_box, small_person).item() == 1.0


def test_annotations_and_scenes(fake_llvip):
    boxes_of = read_annotations(fake_llvip)
    assert len(boxes_of) == 6 * 8
    assert len(boxes_of["010001"]) > 0
    assert len(boxes_of["010001"][0]) == 4
    scenes = group_by_scene(list(boxes_of), 2)
    assert list(scenes) == ["01", "02", "03", "04", "05", "06"]
    assert scenes["01"] == ["010001", "010003", "010005", "010007"]


def test_split_is_complete_disjoint_and_repeatable():
    scenes = {}
    for i in range(1, 27):
        scenes[f"{i:02d}"] = [f"{i:02d}{j:04d}" for j in range(5 + 7 * (i % 3))]
    first = split_scenes(scenes, 0.7, 0.15, 42)
    again = split_scenes(scenes, 0.7, 0.15, 42)
    assert first == again
    check_split(first, scenes)
    train_images = 0
    for scene in first["train"]:
        train_images += len(scenes[scene])
    assert 0.6 < train_images / 319 < 0.8


def test_check_split_finds_a_scene_in_two_splits():
    scenes = {"01": [], "02": [], "03": []}
    with pytest.raises(AssertionError):
        check_split({"train": ["01", "02"], "val": ["02"], "test": ["03"]}, scenes)


def test_background_boxes_follow_the_rule():
    torch.manual_seed(7)
    people = [(100, 100, 130, 170), (200, 90, 225, 150), (20, 20, 28, 40)]
    thermal = torch.full((256, 320), 0.3)
    for x1, y1, x2, y2 in people:
        thermal[y1:y2, x1:x2] = 0.85
    thermal[200:225, 250:300] = 0.9
    sizes = [(30, 70), (25, 60)]
    finder = BackgroundFinder(thermal, people, people[:2], sizes, RULE)
    found = []
    for kind in ["near", "warm", "random"] * 6:
        box, kind_used = finder.find(kind)
        if box is not None:
            found.append(box)
    assert len(found) > 10
    people_tensor = torch.tensor(people, dtype=torch.float)
    for box in found:
        x1, y1, x2, y2 = box
        assert x1 >= 0 and y1 >= 0 and x2 <= 320 and y2 <= 256
        assert iou(box, people_tensor).max() < 0.1
        assert covered_fraction(box, people_tensor).max() < 0.25
        assert (x2 - x1, y2 - y1) in sizes


def test_warm_boxes_land_on_the_warm_car():
    torch.manual_seed(0)
    people = [(100, 100, 130, 170)]
    thermal = torch.full((256, 320), 0.3)
    thermal[100:170, 100:130] = 0.85
    thermal[200:225, 250:300] = 0.9
    thermal[10:20, 10:20] = 0.6
    finder = BackgroundFinder(thermal, people, people, [(30, 70)], RULE)
    car = torch.tensor([[250.0, 200, 300, 225]])
    warm = 0
    for _ in range(3):
        box, kind = finder.find("warm")
        if kind == "warm":
            warm += 1
            assert covered_fraction(box, car).item() > 0
    assert warm >= 2


def test_cut_crops_shape_and_slicing():
    image = (torch.arange(3 * 50 * 40).reshape(3, 50, 40) % 256).to(torch.uint8)
    settings = {"margin": 0.0, "crop_height": 32, "crop_width": 16}
    crops = cut_crops(image, [(0, 0, 16, 32), (10, 5, 30, 45)], settings)
    assert crops.shape == (2, 3, 32, 16)
    assert crops.dtype == torch.uint8
    assert torch.equal(crops[0], image[:, 0:32, 0:16])


def test_prepare_data_end_to_end(crops_folder, data_settings):
    for name in ["train", "val", "test"]:
        data = torch.load(crops_folder / f"crops_{name}.pt")
        assert data["visible"].shape[1:] == (3, 32, 16)
        assert data["thermal"].shape[1:] == (1, 32, 16)
        assert len(data["label"]) == len(data["kind"]) == len(data["box"]) == len(data["image_id"])
    with open(crops_folder / "splits.json", "r", encoding="utf-8") as fp:
        split = json.load(fp)
    assert split["seed"] == 42
    figures = list(Path(data_settings["figures_folder"]).glob("*.png"))
    assert len(figures) == 3
