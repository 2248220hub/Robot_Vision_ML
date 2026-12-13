# 🤖⚽ Robot Soccer Perception

**Object classification and bounding-box regression with small CNNs on the HSLVision robot-soccer dataset, and sliding-window auto-labelling of new Booster T2 robot images.**

![Project overview](assets/project_overview.gif)

<sub>🎬 37-second overview, also as video: [`assets/project_overview.mp4`](assets/project_overview.mp4) · 📄 full report: [`Robot_Vision_Report_Vinoth_Emberumal.pdf`](Robot_Vision_Report_Vinoth_Emberumal.pdf)</sub>

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-F7931E?logo=scikitlearn&logoColor=white)
![Dataset](https://img.shields.io/badge/dataset-HSLVision%20%F0%9F%A4%97-FFD21E)
![CPU](https://img.shields.io/badge/runs%20on-CPU-success)

---

## Contents
- [What this project does](#what-this-project-does)
- [Key results](#key-results)
- [How it works](#how-it-works)
- [Repository structure](#repository-structure)
- [Quick start: reproduce everything](#quick-start-reproduce-everything)
- [Run it in Google Colab](#run-it-in-google-colab)
- [Configuration: datasets, paths and API keys](#configuration-datasets-paths-and-api-keys)
- [Output formats](#output-formats)
- [Troubleshooting](#troubleshooting)
- [Links and credits](#links-and-credits)

---

## What this project does

Robots playing soccer have to recognise the **ball, goalposts, other robots, penalty marks and the L-, T- and X-intersections of the field lines**.
This project solves two perception problems on the [HSLVision](https://huggingface.co/datasets/whirlwind-ams/hslvision) dataset:

| | Problem | Input | Output |
|---|---|---|---|
| 1 | **Classification** | image + bounding box | object class (7 classes + background) |
| 2 | **Box regression** | image patch *around* the object (not cropped to it) + class | bounding box `(x, y, w, h)` |

Then the two trained CNNs are combined into a **sliding-window detector** that labels full images automatically, and the detector is tested on a **new domain**: images taken by a **Booster T2** robot, a robot model that does not appear in HSLVision.

Everything runs on a **normal CPU** (no GPU needed): the networks are small (≈ 200 K parameters) and trained from scratch.

## Key results

![Key results](assets/key_results.png)

| Experiment | Result |
|---|---|
| Classification, 7 object classes (test set, 9 716 patches) | **97.1 %** accuracy (MLP baseline 89.8 %) |
| Box regression (test set) | **mean IoU 0.40**, centre error 5 px in a 64 px patch (mean-box baseline 0.16) |
| Sliding-window detector on full HSLVision images | precision **4 % → 29 %** after adding background windows (≈ 100 → 3 boxes per image) |
| Transfer to Booster T2 images | recall **1 % → 17 %** (IoU ≥ 0.3) after fine-tuning on only 25 labelled T2 images |

## How it works

![Pipeline](assets/pipeline.png)

**Step 1 · data**: every object of HSLVision becomes two 64×64 patches: the box +10 % margin (classification) and a random square window 1.5–3× the object (regression, the target is the box relative to the window). Background patches teach the classifier what is *not* an object.

| Classification patches (one row per class) | Regression patches with the true box |
|:---:|:---:|
| ![](assets/figures/examples_cls.png) | ![](assets/figures/examples_reg.png) |
| **Class distribution (training set)** | **Extra background windows for the detector** |
| ![](assets/figures/class_distribution.png) | ![](assets/figures/extra_background.png) |

**Step 2 · models**: a 4-block CNN (conv–batchnorm–ReLU–maxpool, width 16) for classification (cross-entropy) and the same backbone with a sigmoid head for regression (Smooth-L1). Hyper-parameters (MLP vs CNN, dropout, augmentation, learning rate, width, loss, class input) are chosen on a validation set.

| Classification: confusion matrix (test) | Regression: predicted (red) vs true (green) boxes |
|:---:|:---:|
| ![](assets/figures/cls_confusion.png) | ![](assets/figures/reg_examples.png) |
| **Detector: classifier v1 vs v2 (more background)** | **Auto-labels on HSLVision test images** |
| ![](assets/figures/detector_v1_v2.png) | ![](assets/figures/autolabel_hslvision_v2.png) |

**Step 3 · detector**: square windows of 5–6 sizes slide over the image → the classifier keeps confident non-background windows → the regressor refines each box on a 2× window → non-maximum suppression.

**Step 4 · new robot (T2)**: the HSLVision models fail on the T2 images (new robot, wide-angle camera, 300×247 resolution). Fine-tuning on 25 labelled T2 images fixes a large part of it:

| T2 images: auto-labels vs manual labels | Before (top) and after (bottom) fine-tuning |
|:---:|:---:|
| ![](assets/figures/t2_autolabels.png) | ![](assets/figures/t2_finetuning.png) |

## Repository structure

```
robot-soccer-perception/
├── README.md
├── requirements.txt                       Python dependencies
├── Robot_Vision_Report_Vinoth_Emberumal.pdf   full report (15 pages)
├── src/
│   ├── download_hslvision.py              step 0: download HSLVision from Hugging Face
│   ├── prepare_data.py                    step 1: parquet images -> 64x64 patches (.npz)
│   └── download_t2_batch.py               optional: T2 images from Label Studio (needs an account + API key)
├── notebooks/
│   ├── 01_classification_and_regression.ipynb   hyper-parameter search, final models, test results, detector v1
│   ├── 02_background_retraining_detector.ipynb  classifier v2 with more background, detector evaluation
│   └── 03_t2_autolabelling.ipynb                auto-labelling of T2 images, comparison, fine-tuning
├── models/
│   ├── classifier_regressor_v1.pt         trained in notebook 01 (classifier + regressor + normalisation)
│   └── classifier_regressor_v2.pt         classifier v2 (notebook 02) + regressor, + detector threshold
├── results/t2_predictions/                auto-labels of the T2 batch (Label Studio + HSLVision formats)
├── assets/                                README images, overview video, all figures
└── data/                                  created by the scripts (not in git, see .gitignore)
```

All notebooks are saved **with their outputs**, so you can read every result on GitHub without running anything.

## Quick start: reproduce everything

> Tested with Python 3.13, PyTorch 2.15, scikit-learn 1.9, NumPy 2.5 on a 2-core CPU. Any Python ≥ 3.10 with the versions in `requirements.txt` works.

**1. Clone and install** (a virtual environment keeps your system Python clean)

```bash
git clone https://github.com/<your-username>/robot-soccer-perception.git
cd robot-soccer-perception
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
GPU users: install the CUDA build of PyTorch first from [pytorch.org](https://pytorch.org/get-started/locally/); the code uses the CPU by default and runs fine without a GPU.

**2. Download the dataset** (~2.8 GB, public, no account needed)

```bash
python src/download_hslvision.py          # 3 train + 1 valid + 2 test parquet files -> data/hslvision/
# python src/download_hslvision.py --all  # the whole dataset (~6 GB)
```

**3. Build the patches** (~2 minutes, ~1 GB of `.npz` files)

```bash
python src/prepare_data.py data/hslvision data/patches
```

**4. Run the notebooks in order** (from the `notebooks/` folder)

```bash
cd notebooks
jupyter notebook       # then open 01 -> 02 -> 03 and "Run All"
# or headless:
jupyter nbconvert --to notebook --execute --inplace 01_classification_and_regression.ipynb
jupyter nbconvert --to notebook --execute --inplace 02_background_retraining_detector.ipynb
```

| Step | Time on a 2-core CPU | Produces |
|---|---|---|
| `download_hslvision.py` | depends on your connection | `data/hslvision/*.parquet` |
| `prepare_data.py` | ~2 min | `data/patches/*.npz`, `test_images.pkl` |
| notebook 01 | ~45 min (search 33 min + final models 11 min) | `models/classifier_regressor_v1.pt`, figures |
| notebook 02 | ~12 min | `models/classifier_regressor_v2.pt`, figures |
| notebook 03 | ~5 min | `results/t2_predictions/`, figures |

💡 For a fast test of the whole chain, set fewer epochs: `HW1_EPOCHS=1 jupyter nbconvert --execute ...` (Windows: `set HW1_EPOCHS=1`).
The trained models are already in `models/`, so you can also skip notebook 01 and 02 and only run notebook 03.

**5. (optional) T2 images**: notebook 03 needs the T2 images, which are on the Label Studio server of the Machine Learning course at Sapienza (course account required, see [API keys](#2-label-studio-api-key-t2-images-only)):

```bash
export LABEL_STUDIO_API_KEY=<your personal access token>    # Windows: set LABEL_STUDIO_API_KEY=...
python src/download_t2_batch.py                              # -> data/T2_batch-XXX/
```
Without course access you can still read notebook 03 with all its outputs, and use the predictions in `results/t2_predictions/`. To try the detector on **your own images**, see [Use your own images](#4-use-your-own-images-or-another-dataset).

## Run it in Google Colab

1. Open [colab.research.google.com](https://colab.research.google.com) → *File → Upload notebook* → choose a notebook from `notebooks/`.
2. In the first cell run:
   ```python
   !git clone https://github.com/<your-username>/robot-soccer-perception.git
   %cd robot-soccer-perception
   !pip install -q huggingface_hub pyarrow
   !python src/download_hslvision.py
   !python src/prepare_data.py data/hslvision data/patches
   %cd notebooks
   ```
3. *Runtime → Run all*. A GPU runtime is not necessary (the code uses the CPU; on Colab it is about 2× faster than the times above).

## Configuration: datasets, paths and API keys

Every setting is at the **top of each file**, in a block marked `configuration`, or in an environment variable. Nothing is hidden inside the code.

### 1. Paths and training length (environment variables)

| Variable | Default | Used by | Meaning |
|---|---|---|---|
| `HW1_DATA` | `../data/patches` | notebooks 01, 02 | folder with the `.npz` patches |
| `HW1_FIGS` | `../assets/figures` | notebooks 01, 02, 03 | where figures are saved |
| `HW1_EPOCHS` | `8` | notebook 01 | epochs of each hyper-parameter configuration (the final models use 2×) |
| `HW1_T2` | `../data/T2_batch-021` | notebook 03 | folder with the T2 images and task files |
| `LABEL_STUDIO_API_KEY` | *(none, asked with a prompt)* | `src/download_t2_batch.py` | Label Studio personal access token |
| `HF_TOKEN` | *(none, not needed)* | `src/download_hslvision.py` | only for private / gated Hugging Face datasets |

Linux/macOS: `export HW1_EPOCHS=4`; Windows CMD: `set HW1_EPOCHS=4`; inside a notebook: `os.environ["HW1_EPOCHS"] = "4"` before the first cell.

### 2. Label Studio API key (T2 images only)

- Where to get it: Label Studio → avatar (top right) → **Account & Settings → Personal Access Token → Create → Copy**.
- Where to put it: in the environment variable `LABEL_STUDIO_API_KEY` (or paste it when the script asks). In Colab you can store it in **Secrets** (🔑 icon) and read it with `userdata.get("LABEL_STUDIO_API_KEY")`.
- **Never** write the token in a file or notebook you publish; `.gitignore` already excludes `.env` and `*.token` files.
- Server, student number and output folder are in the `configuration` block of [`src/download_t2_batch.py`](src/download_t2_batch.py): `LS_URL`, `MATRICOLA` (selects the batch: `MATRICOLA % 300 + 1`), `OUT_ROOT`.

### 3. Dataset files and patch settings

| File | Setting | What to change it for |
|---|---|---|
| [`src/download_hslvision.py`](src/download_hslvision.py) | `REPO_ID`, `FILES`, `OUT_DIR` | another Hugging Face dataset with the same format, or more/fewer parquet files |
| [`src/prepare_data.py`](src/prepare_data.py) | `PATCH` (64), `MARGIN` (0.10), `MIN_SIZE` (6), `N_BG` (2), `SCALE_RANGE` (1.5, 3.0) | patch size, crop margin, smallest object, background patches per image, size of the regression window |
| [`src/prepare_data.py`](src/prepare_data.py) | `background_only(..., n_per_image=10, fractions=...)` | number and sizes of the extra background windows |
| notebook 01 | `CLASSES`, `configs`, `reg_configs` | class names, hyper-parameter grids |
| notebooks 02, 03 | `auto_label(..., conf, fractions)`, `nms(..., thr=0.3)` | detector threshold, window sizes, NMS overlap |

The expected parquet columns are `image_id`, `image` (`{"bytes": ...}`), `width`, `height`, `objects` (`{"bbox": [[x, y, w, h], ...], "category": [1..7, ...]}`), as in HSLVision.

### 4. Use your own images or another dataset

- **Another dataset in the same format**: change `REPO_ID` / `FILES` in `download_hslvision.py`, then run `prepare_data.py` and the notebooks as above. If the number of classes changes, update `CLASSES` and `n_out` / the `8` in `one_hot(c, 8)` in the notebooks.
- **Auto-label your own images with the trained models**: put the `.jpg` files in a folder, set `HW1_T2` to that folder and run notebook 03 up to section 3 (the file names must be numbers, e.g. `1.jpg`, `2.jpg`, used as task ids). Sections 4–6 need manual labels and can be skipped.

## Output formats

`results/t2_predictions/<task_id>_pred.json`: one Label Studio annotation per line (coordinates in % of the image):
```json
{"from_name": "bbox", "to_name": "image", "type": "rectanglelabels", "origin": "prediction",
 "original_width": 300, "original_height": 247,
 "value": {"x": 91.38, "y": 2.72, "width": 3.80, "height": 2.71, "rotation": 0, "rectanglelabels": ["L-Intersections"]}}
```

`results/t2_predictions/t2_predictions_hslvision.json`: HSLVision format (pixels), with a confidence score:
```json
{"image_id": 1001, "filename": "1001.jpg", "width": 300, "height": 247,
 "objects": {"id": [1, 2], "area": [76.35, 79.86], "bbox": [[274.13, 6.71, 11.41, 6.69], [184.55, 46.06, 11.54, 6.92]],
             "category": [4, 6], "score": [0.9896, 0.9818]}}
```
Categories: 1 ball · 2 goalpost · 3 robot · 4 L-intersection · 5 penalty mark · 6 T-intersection · 7 X-intersection (0 = background, only inside the model).

## Troubleshooting

| Problem | Fix |
|---|---|
| `FileNotFoundError` / `IndexError` when loading data in a notebook | run steps 2–3 first, and start Jupyter **inside `notebooks/`** (paths are relative: `../data/patches`) |
| `no parquet files in data/hslvision` | run `python src/download_hslvision.py` from the repository root |
| Out of memory | the patches are kept as `uint8` (≈ 1 GB); close other programs or use fewer train files in `FILES` |
| Download from Hugging Face is slow or stops | run the script again: files already downloaded are skipped |
| `ModuleNotFoundError: label_studio_sdk` | only needed for T2: `pip install label-studio-sdk` |
| T2 download: `401 Unauthorized` | wrong or expired token: create a new Personal Access Token |
| Training too slow | `HW1_EPOCHS=2`, or skip notebooks 01–02 and use the models in `models/` |
| Slightly different numbers | seeds are fixed, but PyTorch / BLAS versions and CPU vs GPU change the last digits |

## Links and credits

- **HSLVision dataset**: https://huggingface.co/datasets/whirlwind-ams/hslvision (parquet: `data/train-0000X-of-00009.parquet`, `valid-…`, `test-…`)
- **Label Studio** (annotation tool and Python SDK): https://labelstud.io · https://github.com/HumanSignal/label-studio-sdk
- **PyTorch**: https://pytorch.org · **scikit-learn**: https://scikit-learn.org · **Hugging Face Hub**: https://huggingface.co/docs/huggingface_hub
- Developed for the *Machine Learning* course (Prof. Luca Iocchi), MSc in Artificial Intelligence and Robotics, Sapienza University of Rome. The T2 images belong to the course annotation project and are not redistributed here.
- Generative AI (Claude, Anthropic) was used to help with parts of the code and of the documentation, as declared in the report.

**Author:** Vinoth Emberumal
