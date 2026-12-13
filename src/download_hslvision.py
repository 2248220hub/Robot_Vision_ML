# Robot Soccer Perception - step 0: download the HSLVision dataset from Hugging Face
# Vinoth Emberumal
#
# Dataset: https://huggingface.co/datasets/whirlwind-ams/hslvision  (parquet files, ~470 MB each)
# usage:   python src/download_hslvision.py              -> the 6 files used in the project (~2.8 GB)
#          python src/download_hslvision.py --all        -> the whole dataset (9 train + 2 valid + 2 test files, ~6 GB)
#
# The dataset is public: no token is needed. For a private/gated dataset, run `huggingface-cli login` first
# or set the environment variable HF_TOKEN.

import os, sys
from huggingface_hub import hf_hub_download

# ---- configuration (change here to use another dataset or another subset) -----------------
REPO_ID = "whirlwind-ams/hslvision"
OUT_DIR = os.path.join("data", "hslvision")
FILES = ["train-00000-of-00009", "train-00001-of-00009", "train-00002-of-00009",
         "valid-00000-of-00002",
         "test-00000-of-00002", "test-00001-of-00002"]
ALL_FILES = [f"train-{i:05d}-of-00009" for i in range(9)] + \
            [f"valid-{i:05d}-of-00002" for i in range(2)] + \
            [f"test-{i:05d}-of-00002" for i in range(2)]
# --------------------------------------------------------------------------------------------

if __name__ == "__main__":
    files = ALL_FILES if "--all" in sys.argv else FILES
    os.makedirs(OUT_DIR, exist_ok=True)
    for name in files:
        target = os.path.join(OUT_DIR, name + ".parquet")
        if os.path.exists(target):
            print("already downloaded:", target)
            continue
        path = hf_hub_download(repo_id=REPO_ID, repo_type="dataset", filename=f"data/{name}.parquet",
                               local_dir=OUT_DIR)
        # hf_hub_download keeps the "data/" sub-folder of the repository: move the file up
        os.replace(path, target)
        print("downloaded:", target, f"({os.path.getsize(target) / 1e6:.0f} MB)")
    sub = os.path.join(OUT_DIR, "data")
    if os.path.isdir(sub) and not os.listdir(sub):
        os.rmdir(sub)
    print("done, files in", OUT_DIR)
