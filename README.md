# Seeing in the Dark

Marc Chehwan, Joseph AbdelKarim. Programming for AI and ML, USJ / ESIB, 2026.

## The idea

We cut small crops out of night-time street images (LLVIP): pedestrian or background?
We answer with the visible image only, the thermal image only, and both together (fusion).
Then we damage the visible images on purpose: darker, blurrier, noisier.
Question: is fusion better than one camera alone, and does it stay good when the visible image is bad?
The data is described in [DATASHEET.md](DATASHEET.md), the goal in [GOAL.md](GOAL.md).

## Install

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
python run_experiment.py configs/first_networks.json  # the four networks (needs a GPU)
python run_experiment.py configs/three_seeds.json     # the same with seeds 0, 1, 2 (needs a GPU)
python run_experiment.py configs/final_test.json      # the final run, once, on the test split (needs a GPU)
pytest                                                # the tests
```

Each experiment writes its tables and figures to `results/<name>/`.

The networks were trained on a free Kaggle GPU: `python kaggle/make_package.py` builds two zips,
upload them as two **private** Kaggle datasets, add them to a notebook made from
`kaggle/train_on_kaggle.ipynb`, write the experiment file in `CONFIG` (first code cell),
choose a GPU, and Save & Run All.

## Results

Balanced accuracy (%) on the validation split, seed 0 (`results/first_networks/results.md`).
Only the visible crops are damaged.

| model | clean | dark 0.1 | blur 9 | noise 0.2 |
|---|---:|---:|---:|---:|
| majority (baseline) | 50.0 | 50.0 | 50.0 | 50.0 |
| heat rule (baseline) | 56.4 | 56.4 | 56.4 | 56.4 |
| visible only | 96.6 | 70.6 | 90.3 | 52.1 |
| thermal only | 99.5 | 99.5 | 99.5 | 99.5 |
| early fusion | 99.2 | 99.0 | 98.0 | 93.8 |
| late fusion | 99.3 | 99.3 | 99.2 | 99.0 |

![Balanced accuracy of each model as the visible crops get worse](results/first_networks/comparison_balanced_accuracy.png)

## Not ours

LLVIP (Jia et al., ICCV Workshops 2021, non-commercial research licence); the ResNet-18
pretrained on ImageNet from torchvision; PyTorch, NumPy, Matplotlib, Pillow, pytest.
