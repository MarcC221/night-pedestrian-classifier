"""Authors: Marc Chehwan, Joseph AbdelKarim"""
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def box_areas(boxes):
    """Area of each box: boxes (M, 4) -> (M,)."""
    widths = boxes[:, 2] - boxes[:, 0]
    heights = boxes[:, 3] - boxes[:, 1]
    return widths * heights


def shared_areas(box, boxes):
    """Area shared by one box (x1, y1, x2, y2) and each of the boxes (M, 4) -> (M,).

    The shared part of two rectangles is a rectangle too. Its left side is the larger of
    the two left sides, its right side the smaller of the two right sides (the same for
    the top and the bottom). If the boxes do not touch, its width or its height is
    negative, and clamp(min=0) turns it into 0.
    """
    x1, y1, x2, y2 = box
    left = boxes[:, 0].clamp(min=x1)
    top = boxes[:, 1].clamp(min=y1)
    right = boxes[:, 2].clamp(max=x2)
    bottom = boxes[:, 3].clamp(max=y2)
    widths = (right - left).clamp(min=0)
    heights = (bottom - top).clamp(min=0)
    return widths * heights


def iou(box, boxes):
    """Intersection over union of one box with each of the boxes (M, 4) -> (M,).

    1 means the two boxes are the same, 0 means they do not touch.
    """
    x1, y1, x2, y2 = box
    area = (x2 - x1) * (y2 - y1)
    shared = shared_areas(box, boxes)
    return shared / (area + box_areas(boxes) - shared)


def covered_fraction(box, boxes):
    """Share of each of the boxes (M, 4) that lies inside one box -> (M,)."""
    return shared_areas(box, boxes) / box_areas(boxes)


def random_number(low, high):
    """A random decimal number between low and high."""
    return low + (high - low) * torch.rand(1).item()


def random_index(n):
    """A random whole number from 0 to n - 1: a random position in a list of n items."""
    return torch.randint(0, n, (1,)).item()


def make_box(x1, y1, width, height):
    """A box from its top-left corner and its size.

    Only the corner is rounded, so the size stays exactly the size of a pedestrian box.
    """
    x1 = round(x1)
    y1 = round(y1)
    return (x1, y1, x1 + width, y1 + height)


def warm_pixels(thermal, people):
    """The (row, column) of every pixel that is as warm as a pedestrian, away from them.

    thermal: (H, W), values in [0, 1]. people: the list of pedestrian boxes of the image.
    "As warm as a pedestrian" = at least the median value of the pixels inside the
    pedestrian boxes. "Away" = outside every pedestrian box grown by half its size.
    """
    inside = torch.zeros_like(thermal, dtype=torch.bool)
    away = torch.ones_like(thermal, dtype=torch.bool)
    for x1, y1, x2, y2 in people:
        inside[y1:y2, x1:x2] = True
        half_width = (x2 - x1) // 2
        half_height = (y2 - y1) // 2
        away[max(0, y1 - half_height):y2 + half_height, max(0, x1 - half_width):x2 + half_width] = False
    person_heat = thermal[inside].median()
    warm = (thermal >= person_heat) & away
    return warm.nonzero()


class BackgroundFinder:
    """Finds the background boxes of one image pair, one at a time."""

    def __init__(self, thermal, people, positives, sizes, settings):
        """thermal: (H, W) in [0, 1]. people: every pedestrian box of the image.
        positives: the pedestrian boxes cut as pedestrian crops.
        sizes: the (width, height) of the pedestrian boxes of the split."""
        self.__height = thermal.shape[0]
        self.__width = thermal.shape[1]
        self.__people = torch.tensor(people, dtype=torch.float)
        self.__positives = positives
        self.__sizes = sizes
        self.__settings = settings
        self.__warm = warm_pixels(thermal, people)
        self.__chosen = []

    def find(self, kind):
        """A new background box of this kind, as (box, kind).

        If this kind finds no box that follows the rule, a random box is tried instead,
        and the kind given back is "random". If that fails too, the box is None.
        """
        kinds = [kind]
        if kind != "random":
            kinds.append("random")
        for kind_now in kinds:
            for _ in range(self.__settings["attempts"]):
                box = self.__propose(kind_now)
                if box is not None and self.__follows_rule(box):
                    self.__chosen.append(box)
                    return box, kind_now
        return None, kind

    def __propose(self, kind):
        """One candidate box of this kind. It may break the rule. None if there is no candidate."""
        if kind == "near":
            x1, y1, x2, y2 = self.__positives[random_index(len(self.__positives))]
            width = x2 - x1
            height = y2 - y1
            shift = random_number(1.0, 1.6) * width
            if torch.rand(1).item() < 0.5:
                shift = -shift
            return make_box(x1 + shift, y1 + random_number(-0.2, 0.2) * height, width, height)

        width, height = self.__sizes[random_index(len(self.__sizes))]
        if kind == "warm":
            if len(self.__warm) == 0:
                return None
            row, column = self.__warm[random_index(len(self.__warm))].tolist()
            return make_box(column - width / 2, row - height / 2, width, height)
        x1 = random_number(0, self.__width - width)
        y1 = random_number(0, self.__height - height)
        return make_box(x1, y1, width, height)

    def __follows_rule(self, box):
        """True if the box follows points 2 to 5 of the rule (point 1 is true by construction)."""
        x1, y1, x2, y2 = box
        if x1 < 0 or y1 < 0 or x2 > self.__width or y2 > self.__height:
            return False
        if iou(box, self.__people).max() >= self.__settings["max_iou"]:
            return False
        if covered_fraction(box, self.__people).max() >= self.__settings["max_covered"]:
            return False
        if len(self.__chosen) > 0:
            others = torch.tensor(self.__chosen, dtype=torch.float)
            if iou(box, others).max() >= self.__settings["max_iou_between_negatives"]:
                return False
        return True


def load_image(path, channels):
    """An image file as a uint8 tensor (C, H, W), values 0 to 255.

    channels = 3 for a visible image (red, green, blue), 1 for a thermal image (grey).
    """
    with Image.open(path) as image:
        if channels == 3:
            pixels = np.array(image.convert("RGB"))
        else:
            pixels = np.array(image.convert("L"))
    pixels = torch.from_numpy(pixels)
    if channels == 3:
        return pixels.permute(2, 0, 1)
    return pixels[None]


def tall_boxes(boxes, min_height):
    """The boxes at least min_height pixels tall: the pedestrians we cut as crops."""
    return [box for box in boxes if box[3] - box[1] >= min_height]


def cut_crops(image, boxes, settings):
    """Cut each box, plus a margin, out of an image (C, H, W), and resize it.

    Returns a uint8 tensor (N, C, crop_height, crop_width): one crop per box.
    """
    channels, height, width = image.shape
    size = (settings["crop_height"], settings["crop_width"])
    crops = []
    for x1, y1, x2, y2 in boxes:
        margin_x = settings["margin"] * (x2 - x1)
        margin_y = settings["margin"] * (y2 - y1)
        left = max(0, round(x1 - margin_x))
        top = max(0, round(y1 - margin_y))
        right = min(width, round(x2 + margin_x))
        bottom = min(height, round(y2 + margin_y))
        patch = image[:, top:bottom, left:right]
        patch = patch[None].float()
        resized = F.interpolate(patch, size=size, mode="bilinear", antialias=True)
        crops.append(resized[0])
    crops = torch.stack(crops)
    return crops.round().clamp(0, 255).to(torch.uint8)


def build_split(image_ids, boxes_of, visible_paths, thermal_paths, settings):
    """All the crop pairs of one split, in a dictionary:

        "visible"   (N, 3, H, W) uint8       "thermal"  (N, 1, H, W) uint8
        "label"     (N,): 1 = pedestrian, 0 = background
        "kind"      list of N words: pedestrian, near, warm or random
        "image_id"  list of N image names    "box"      list of N boxes
    """
    sizes = []
    for image_id in image_ids:
        for x1, y1, x2, y2 in tall_boxes(boxes_of[image_id], settings["min_height"]):
            sizes.append((x2 - x1, y2 - y1))

    kind_order = settings["negative_kinds"]
    turn = 0
    visible_crops = []
    thermal_crops = []
    labels = []
    kinds = []
    ids = []
    all_boxes = []
    for count, image_id in enumerate(image_ids):
        positives = tall_boxes(boxes_of[image_id], settings["min_height"])
        if len(positives) == 0:
            continue
        visible = load_image(visible_paths[image_id], 3)
        thermal = load_image(thermal_paths[image_id], 1)
        finder = BackgroundFinder(thermal[0].float() / 255, boxes_of[image_id], positives, sizes, settings)
        negatives = []
        negative_kinds = []
        for _ in positives:
            box, kind = finder.find(kind_order[turn % len(kind_order)])
            turn += 1
            if box is not None:
                negatives.append(box)
                negative_kinds.append(kind)

        boxes = positives + negatives
        visible_crops.append(cut_crops(visible, boxes, settings))
        thermal_crops.append(cut_crops(thermal, boxes, settings))
        labels += [1] * len(positives) + [0] * len(negatives)
        kinds += ["pedestrian"] * len(positives) + negative_kinds
        ids += [image_id] * len(boxes)
        all_boxes += boxes
        if (count + 1) % 200 == 0:
            print(f"    {count + 1}/{len(image_ids)} images, {len(labels)} crops")

    return {
        "visible": torch.cat(visible_crops),
        "thermal": torch.cat(thermal_crops),
        "label": torch.tensor(labels),
        "kind": kinds,
        "image_id": ids,
        "box": all_boxes,
    }
