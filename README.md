# Seeing in the Dark

Marc Chehwan, Joseph AbdelKarim. Programming for AI and ML, USJ / ESIB, 2026.

## The idea

We cut small crops out of night-time street images (LLVIP): pedestrian or background?
We answer with the visible image only, the thermal image only, and both together (fusion).
Then we damage the visible images on purpose: darker, blurrier, noisier.
Question: is fusion better than one camera alone, and does it stay good when the visible image is bad?
The data is described in [DATASHEET.md](DATASHEET.md), the goal in [GOAL.md](GOAL.md).

## Install

With Python 3.11 (we used 3.11.9):

```bash
pip install -r requirements.txt
```

Download LLVIP from <https://github.com/bupt-ai-cz/LLVIP/blob/main/download_dataset.md> and
unzip it into `data/`, so that `data/LLVIP/Annotations/` exists. It is not in this repository
(LLVIP licence).

## Run

From the project folder:

```bash
python prepare_data.py configs/data.json              # crops, split, data figures
python run_experiment.py configs/baselines.json       # the two baselines
python run_experiment.py configs/smoke.json           # a laptop check: the six models on 256 crops, 2 epochs
python run_experiment.py configs/first_networks.json  # the four networks (needs a GPU)
python run_experiment.py configs/three_seeds.json     # the same with seeds 0, 1, 2 (needs a GPU)
python run_experiment.py configs/final_test.json      # the final run, once, on the test split (needs a GPU)
python look_closer.py configs/look_closer.json        # the wrong answers of late fusion (needs the trained network, see Demo)
pytest                                                # the tests
```

Each experiment writes its tables and figures to `results/<name>/`.

The networks were trained on a free Kaggle GPU: `python kaggle/make_package.py` builds two zips,
upload them as two **private** Kaggle datasets, add them to a notebook made from
`kaggle/train_on_kaggle.ipynb`, write the experiment file in `CONFIG` (first code cell),
choose a GPU, and Save & Run All.

## Results

Balanced accuracy (%) on the test split, measured once: mean ± standard deviation over the
seeds 0, 1, 2 (`results/final_test/results.md`). Only the visible crops are damaged; the
columns show the strongest level of each damage.

| model | clean | dark 0.1 | blur 9 | noise 0.2 |
|---|---:|---:|---:|---:|
| majority (baseline) | 50.0 ± 0.0 | 50.0 ± 0.0 | 50.0 ± 0.0 | 50.0 ± 0.0 |
| heat rule (baseline) | 55.7 ± 0.0 | 55.7 ± 0.0 | 55.7 ± 0.0 | 55.7 ± 0.0 |
| visible only | 96.8 ± 0.4 | 68.4 ± 3.8 | 92.1 ± 1.8 | 51.2 ± 0.9 |
| thermal only | 98.9 ± 0.1 | 98.9 ± 0.1 | 98.9 ± 0.1 | 98.9 ± 0.1 |
| early fusion | 99.1 ± 0.1 | 98.5 ± 0.3 | 98.2 ± 0.7 | 81.8 ± 15.5 |
| late fusion | 99.2 ± 0.1 | 99.0 ± 0.3 | 99.3 ± 0.1 | 98.2 ± 1.0 |

Against [GOAL.md](GOAL.md): on clean crops, late fusion beats thermal only in all three seeds,
but by 0.34 points, below our 1-point bar (question 1: no). When the visible crops are damaged,
it stays within 2 points of thermal only and loses at least 10 points less than visible only,
except under blur 9, which costs visible only just 4.7 points (question 2: not fully met, because of blur).

![Balanced accuracy of each model as the visible crops get worse](results/final_test/comparison_balanced_accuracy.png)

## Demo

Give a visible photo, its thermal photo and a box (x1 y1 x2 y2, in pixels): the late-fusion
network says whether there is a pedestrian in the box. The last number is optional and makes
the visible photo darker (0.1 = ten times darker).

```bash
python demo/demo.py data/LLVIP/visible/test/210046.jpg data/LLVIP/infrared/test/210046.jpg 912 575 1054 885 0.1
```

It needs the trained network `checkpoints/first_networks/late_fusion_seed0.pt`: download it
from the Releases page of this repository into that folder.

![The demo: a pedestrian found in a photo made ten times darker](demo/answer.png)

## Not ours

LLVIP (Jia et al., ICCV Workshops 2021, non-commercial research licence); the ResNet-18
pretrained on ImageNet from torchvision; PyTorch, NumPy, Matplotlib, Pillow, pytest.
