# Robot Soccer Perception - optional: download a batch of T2 robot images from Label Studio
# Vinoth Emberumal
#
# The T2 images (Booster T2 robots, not present in HSLVision) are hosted on the Label Studio server of the
# Machine Learning course at Sapienza: an account on that server is needed (course students only).
# The project has 300 batches of 50 images; the batch is computed from the student number (matricola).
#
# usage (local):  export LABEL_STUDIO_API_KEY=<your Personal Access Token>      (Windows: set LABEL_STUDIO_API_KEY=...)
#                 python src/download_t2_batch.py
# usage (Colab):  !pip install label-studio-sdk  then paste this file in a cell; the token is asked with a prompt
#
# The token is in Label Studio -> avatar (top right) -> Account & Settings -> Personal Access Token.
# Never write the token in this file or in a notebook that you publish.

import os, json, getpass, requests
from io import BytesIO
from urllib.parse import urljoin
from PIL import Image
from label_studio_sdk import LabelStudio

# ---- configuration ----------------------------------------------------------------------------
LS_URL = "https://remotelabs.uniroma1.it/labelstudio"     # Label Studio server
MATRICOLA = 2248220                                       # your student number -> your batch
OUT_ROOT = "data"
# ------------------------------------------------------------------------------------------------

api_key = os.environ.get("LABEL_STUDIO_API_KEY") or getpass.getpass("Label Studio Personal Access Token: ")
ls = LabelStudio(base_url=LS_URL, api_key=api_key)
print("Connected as:", ls.users.whoami().email)

batch = MATRICOLA % 300 + 1
out = os.path.join(OUT_ROOT, f"T2_batch-{batch:03d}")
target_task_ids = range((batch - 1) * 50 + 1, (batch - 1) * 50 + 50)    # rule of the course notebook
print(f"batch-{batch:03d}: tasks {target_task_ids.start}..{target_task_ids.stop - 1}")

# short-lived bearer token from the Personal Access Token (as in the course notebook)
resp = requests.post(urljoin(LS_URL + "/", "api/token/refresh/"), json={"refresh": api_key}, timeout=30)
headers = {"Authorization": f"Bearer {resp.json()['access']}"} if resp.status_code == 200 else {"Authorization": f"Token {api_key}"}

os.makedirs(out, exist_ok=True)
for task_id in target_task_ids:
    task = ls.tasks.get(id=task_id)
    url = task.data["image"]
    if not url.startswith(("http://", "https://")):
        url = urljoin(LS_URL + "/", url.lstrip("/"))
    r = requests.get(url, headers=headers, timeout=60)
    r.raise_for_status()
    Image.open(BytesIO(r.content)).convert("RGB").save(os.path.join(out, f"{task_id}.jpg"), quality=95)
    with open(os.path.join(out, f"{task_id}.json"), "w") as f:
        json.dump(task.model_dump(), f, indent=2, default=str)      # includes the manual annotations, if any
    print("saved task", task_id)

try:                                   # in Colab: also download a zip of the folder
    from google.colab import files
    import shutil
    files.download(shutil.make_archive(out, "zip", out))
except ImportError:
    pass
print("done:", out)
