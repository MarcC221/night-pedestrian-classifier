"""Authors: Marc Chehwan, Joseph AbdelKarim"""
import sys
import zipfile
from pathlib import Path

import torch

UPLOAD = Path("kaggle/upload")
WEIGHTS = Path(torch.hub.get_dir()) / "checkpoints" / "resnet18-f37072fd.pth"


def build_code_zip():
    """The .py and .json files of the code, with their folders."""
    files = list(Path("seeing_dark").glob("*.py")) + list(Path("configs").glob("*.json"))
    files += [Path("prepare_data.py"), Path("run_experiment.py")]
    with zipfile.ZipFile(UPLOAD / "seeing-dark-code.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for path in files:
            archive.write(path, path.as_posix())
    print(f"seeing-dark-code.zip: {len(files)} files")


def build_data_zip():
    """The three crop files, and the pretrained weights so that Kaggle needs no internet."""
    with zipfile.ZipFile(UPLOAD / "seeing-dark-data.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for name in ["crops_train.pt", "crops_val.pt", "crops_test.pt"]:
            path = Path("data/processed") / name
            assert path.exists(), f"{path} not found: run  python prepare_data.py configs/data.json  first"
            print(f"  adding {name}")
            archive.write(path, f"crops/{name}")
        if WEIGHTS.exists():
            archive.write(WEIGHTS, f"weights/{WEIGHTS.name}")
        else:
            print("  the ResNet-18 weights are not on this computer: Kaggle will download them (Internet on)")
    size = (UPLOAD / "seeing-dark-data.zip").stat().st_size / 1e6
    print(f"seeing-dark-data.zip: {size:.0f} MB")


UPLOAD.mkdir(parents=True, exist_ok=True)
what = "all"
if len(sys.argv) > 1:
    what = sys.argv[1]
if what == "code" or what == "all":
    build_code_zip()
if what == "data" or what == "all":
    build_data_zip()
