"""Authors: Marc Chehwan, Joseph AbdelKarim"""
import json
import random
import xml.etree.ElementTree as ET
from pathlib import Path


def read_boxes(xml_path):
    """The pedestrian boxes of one XML file, as a list of (x1, y1, x2, y2) tuples."""
    root = ET.parse(xml_path).getroot()
    boxes = []
    for obj in root.findall("object"):
        box = obj.find("bndbox")
        x1 = int(float(box.find("xmin").text))
        y1 = int(float(box.find("ymin").text))
        x2 = int(float(box.find("xmax").text))
        y2 = int(float(box.find("ymax").text))
        if x2 > x1 and y2 > y1:
            boxes.append((x1, y1, x2, y2))
    return boxes


def read_annotations(llvip_folder):
    """Dictionary image id -> list of boxes, for every annotation file."""
    xml_paths = list((Path(llvip_folder) / "Annotations").glob("*.xml"))
    xml_paths.sort()
    annotations = {}
    for xml_path in xml_paths:
        annotations[xml_path.stem] = read_boxes(xml_path)
    return annotations


def find_images(llvip_folder, camera):
    """Dictionary image id -> path of the image file, for one camera ("visible" or "infrared")."""
    paths = {}
    for path in (Path(llvip_folder) / camera).glob("*/*.jpg"):
        paths[path.stem] = path
    return paths


def scene_of(image_id):
    """The scene (the filming location) of an image: the first two digits of its name."""
    return image_id[:2]


def group_by_scene(image_ids, frame_step):
    """Dictionary scene -> list of image ids, keeping one frame in frame_step."""
    image_ids = list(image_ids)
    image_ids.sort()
    scenes = {}
    for image_id in image_ids:
        scene = scene_of(image_id)
        if scene not in scenes:
            scenes[scene] = []
        scenes[scene].append(image_id)
    for scene in scenes:
        scenes[scene] = scenes[scene][::frame_step]
    return scenes


def split_scenes(scenes, train_share, val_share, seed):
    """Dictionary split name -> list of scenes. Every scene goes, whole, to one split.

    The scenes are shuffled with the seed. Then each scene, in turn, goes to the split
    that is furthest below its target number of images: train_share of all the images
    for train, val_share for val, and the rest for test.
    """
    order = list(scenes)
    order.sort()
    random.seed(seed)
    random.shuffle(order)

    total = 0
    for scene in order:
        total += len(scenes[scene])
    targets = {"train": train_share * total, "val": val_share * total,
               "test": (1 - train_share - val_share) * total}
    counts = {"train": 0, "val": 0, "test": 0}
    split = {"train": [], "val": [], "test": []}
    for scene in order:
        chosen = "train"
        for name in counts:
            if targets[name] - counts[name] > targets[chosen] - counts[chosen]:
                chosen = name
        split[chosen].append(scene)
        counts[chosen] += len(scenes[scene])
    for name in split:
        split[name].sort()
    return split


def check_split(split, scenes):
    """Stop the program if a scene is in two splits, or in no split. Checked with a set."""
    seen = set()
    for name in split:
        for scene in split[name]:
            assert scene not in seen, f"scene {scene} is in two splits"
            seen.add(scene)
    assert seen == set(scenes), "some scenes are in no split"


def save_split(split, images_of_split, seed, path):
    """Write the seed, and the scenes and images of each split, to a JSON file."""
    with open(path, "w", encoding="utf-8") as fp:
        json.dump({"seed": seed, "scenes": split, "images": images_of_split}, fp, indent=1)
