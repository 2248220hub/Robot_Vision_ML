# Robot Soccer Perception - step 1: data preparation
# Vinoth Emberumal
# Reads the HSLVision parquet files (downloaded from huggingface.co/datasets/whirlwind-ams/hslvision)
# and builds the small datasets used in the notebook:
#   - classification patches: crop of the bounding box (+10% margin) resized to 64x64, label = class 1..7
#     plus "background" patches (label 0) taken where there is no object (used later for auto-labelling)
#   - regression patches: a random window around the true box (NOT cropped to the box),
#     resized to 64x64, target = box (x, y, w, h) relative to the window, in [0, 1]
#
# usage:  python src/prepare_data.py data/hslvision data/patches   (all the downloaded parquet files, ~2 minutes)

import io, os, sys, glob, pickle
import numpy as np
import pyarrow.parquet as pq
from PIL import Image

PATCH = 64          # size of every patch (PATCH x PATCH x 3)
MARGIN = 0.10       # margin added around the box for classification
MIN_SIZE = 6        # boxes smaller than this (pixels) are skipped
N_BG = 2            # background patches per image
SCALE_RANGE = (1.5, 3.0)   # regression window = scale * max(w, h)

rng = np.random.default_rng(2026)


def iou(a, b):
    # boxes in (x, y, w, h)
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[0] + a[2], b[0] + b[2]), min(a[1] + a[3], b[1] + b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    return inter / (a[2] * a[3] + b[2] * b[3] - inter + 1e-9)


def crop(img, x, y, w, h):
    # PIL fills with black the part of the window outside the image
    return np.asarray(img.crop((int(round(x)), int(round(y)), int(round(x + w)), int(round(y + h))))
                      .resize((PATCH, PATCH), Image.BILINEAR), dtype=np.uint8)


def process_split(files, keep_images=0):
    Xc, yc, Xr, yr, cr = [], [], [], [], []
    images = []           # a few full images (jpeg bytes + boxes) for the detection demo
    n_img = 0
    for f in files:
        pf = pq.ParquetFile(f)
        for batch in pf.iter_batches(batch_size=8, columns=["image_id", "image", "width", "height", "objects"]):
            for row in batch.to_pylist():
                n_img += 1
                img = Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB")
                W, H = img.size
                boxes = row["objects"]["bbox"]
                cats = row["objects"]["category"]
                if len(images) < keep_images:
                    images.append({"image_id": row["image_id"], "jpeg": row["image"]["bytes"],
                                   "bbox": boxes, "category": cats, "width": W, "height": H})
                for (x, y, w, h), c in zip(boxes, cats):
                    if w < MIN_SIZE or h < MIN_SIZE:
                        continue
                    # 1) classification patch: box + margin
                    Xc.append(crop(img, x - MARGIN * w, y - MARGIN * h, w * (1 + 2 * MARGIN), h * (1 + 2 * MARGIN)))
                    yc.append(c)
                    # 2) regression patch: random square window that contains the whole box
                    side = max(w, h) * rng.uniform(*SCALE_RANGE)
                    wx = x - rng.uniform(0, side - w)
                    wy = y - rng.uniform(0, side - h)
                    Xr.append(crop(img, wx, wy, side, side))
                    yr.append([(x - wx) / side, (y - wy) / side, w / side, h / side])
                    cr.append(c)
                # 3) background patches: random windows that do not overlap any object
                found, tries = 0, 0
                while found < N_BG and tries < 50:
                    tries += 1
                    s = rng.uniform(32, min(W, H) / 3)
                    bx, by = rng.uniform(0, W - s), rng.uniform(0, H - s)
                    if all(iou((bx, by, s, s), b) < 0.05 for b in boxes):
                        Xc.append(crop(img, bx, by, s, s))
                        yc.append(0)
                        found += 1
            if n_img % 200 < 8:
                print(f"  {os.path.basename(f)}: {n_img} images, {len(yc)} cls patches, {len(yr)} reg patches", flush=True)
    return (np.array(Xc, np.uint8), np.array(yc, np.int64), np.array(Xr, np.uint8),
            np.array(yr, np.float32), np.array(cr, np.int64), images)


def background_only(files, n_per_image=10, fractions=(0.04, 0.07, 0.12, 0.2, 0.35)):
    # extra background patches for the sliding-window detector (Part 2): windows with the same sizes used by the
    # detector, placed at random, kept only if IoU < 0.3 with every object (so they can also cut part of an object)
    Xb = []
    for f in files:
        pf = pq.ParquetFile(f)
        for batch in pf.iter_batches(batch_size=8, columns=["image", "objects"]):
            for row in batch.to_pylist():
                img = Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB")
                W, H = img.size
                boxes = row["objects"]["bbox"]
                found, tries = 0, 0
                while found < n_per_image and tries < 200:
                    tries += 1
                    s = min(W, H) * fractions[rng.integers(len(fractions))]
                    bx, by = rng.uniform(0, W - s), rng.uniform(0, H - s)
                    if all(iou((bx, by, s, s), b) < 0.3 for b in boxes):
                        Xb.append(crop(img, bx, by, s, s))
                        found += 1
    return np.array(Xb, np.uint8)


def process_file(f, out):
    name = os.path.basename(f).split("-of-")[0]          # e.g. train-00001
    keep = 40 if name == "test-00000" else 0
    Xc, yc, Xr, yr, cr, images = process_split([f], keep_images=keep)
    np.savez_compressed(os.path.join(out, name + ".npz"), Xc=Xc, yc=yc, Xr=Xr, yr=yr, cr=cr)
    if images:
        with open(os.path.join(out, "test_images.pkl"), "wb") as fh:
            pickle.dump(images, fh)
    print(name, "classes:", np.bincount(yc, minlength=8), flush=True)


def process_background(f, out):
    name = os.path.basename(f).split("-of-")[0]
    Xb = background_only([f])
    np.savez_compressed(os.path.join(out, "bg_" + name + ".npz"), Xb=Xb)
    print(name, "background patches:", len(Xb), flush=True)


if __name__ == "__main__":
    # python src/prepare_data.py <parquet folder> <output folder>        -> everything (patches + extra background)
    # python src/prepare_data.py <parquet file> <output folder>          -> patches of one file
    # python src/prepare_data.py <parquet file> <output folder> background -> extra background of one file
    src, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    if os.path.isdir(src):
        files = sorted(glob.glob(os.path.join(src, "*.parquet")))
        if not files:
            sys.exit(f"no parquet files in {src}: run src/download_hslvision.py first")
        for f in files:
            process_file(f, out)
            if os.path.basename(f).startswith(("train-", "valid-")):
                process_background(f, out)
    elif len(sys.argv) > 3 and sys.argv[3] == "background":
        process_background(src, out)
    else:
        process_file(src, out)
