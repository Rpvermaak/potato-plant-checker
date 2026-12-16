# Potato Plant Checker (Capstone 1) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.
>
> **For this project:** Ruben writes every line of code himself. Claude explains each step, gives hints, and reviews Ruben's code before each commit (teach mode). Claude does not write project code unless Ruben asks.

**Goal:** A web service that takes a phone photo of a potato plant and returns `healthy`, `early_blight`, `late_blight`, `pest` or `unsure`, with probabilities.

**Architecture:** `prepare_data.py` builds a 4,159-image working set from two field-photo datasets. The notebook does the EDA and model experiments. `train.py` trains the chosen PyTorch transfer-learning model and exports ONNX. `predict.py` serves it with FastAPI and onnxruntime in Docker on Render.

**Where things run:** GPU training (Task 4 experiments, Task 6 `train.py`) runs on a Colab T4 GPU through the Google Colab extension in VS Code. Everything else runs on the Mac with uv: data download and preparation, tests, EDA, the leakage check, the service, Docker, and the South African check. Colab only ever sees committed code (cloned from GitHub) and the prepared images (downloaded from a Google Drive link). Trained model files come back to the Mac and are committed from there.

**Tech Stack:** Python 3.12, uv, PyTorch + torchvision (training only), onnx, onnxruntime, Pillow, NumPy, pandas, scikit-learn, FastAPI, uvicorn, python-multipart, pytest, Docker, Render. Training: Google Colab (T4 GPU) via the VS Code Colab extension, gdown.

**Spec:** `docs/superpowers/specs/2026-12-03-potato-plant-checker-capstone1-design.md` (copied into the new repo as `docs/design.md` in Task 0).

## Timeline

| Task | What | Done by |
| :-- | :-- | :-- |
| — | HW9 commit, push, submit | Mon 7 Dec |
| 0 | Repo, environment, ask contact for photos | Tue 8 Dec |
| 1 | Download and prepare data | Thu 10 Dec |
| 2 | Shared image preprocessing | Sat 12 Dec |
| 3 | EDA in the notebook | Sun 13 Dec |
| 4 | Model experiments and tuning | Sat 19 Dec |
| 5 | Leakage check, final classes | Sun 20 Dec |
| 6 | `train.py` and ONNX export | Tue 22 Dec |
| 7 | FastAPI service | Sun 27 Dec |
| 8 | Docker and Render | Wed 30 Dec |
| 9 | South African photo check, README, submit | Sat 2 Jan (buffer to Mon 4 Jan) |

## Global Constraints

- Classes and order: `["healthy", "early_blight", "late_blight", "pest"]` (or the first three if Task 5 drops pest).
- Seed 42 everywhere (subsample, split, PyTorch).
- Tanzania subsample: 1,000 images per class. Split 70/15/15, stratified on `label` + `source`.
- Stored image size 256×256; model input 224×224, RGB, scaled to 0–1, then ImageNet mean `[0.485, 0.456, 0.406]`, std `[0.229, 0.224, 0.225]`, layout `(1, 3, 224, 224)` float32.
- Every loaded photo: `ImageOps.exif_transpose`, then `.convert("RGB")`.
- `unsure` threshold: top probability < 0.6.
- Leakage rule: > 10% of Indonesian non-pest test photos predicted `pest` → drop pest.
- Main metric: macro F1 on the test set.
- Service image has no PyTorch. Model files: `model/potato_checker.onnx`, `model/classes.json`.
- `data/` and the contact's photos are not committed (README explains how to download).
- Paths in `data/manifest.csv` are relative to the repo root (`data/processed/...`), so the same manifest works on the Mac and on Colab.
- Device: `"cuda"` if available, else `"mps"`, else `"cpu"`. The same code runs on Colab, the Mac and a reviewer's laptop.
- Colab runs only pushed code: commit and push before each Colab session.
- Colab data: `data/processed/` and `data/manifest.csv` zipped as `processed.zip`, on Google Drive shared as "anyone with the link", fetched with `gdown`.
- Git commits: no AI co-author lines.

## Review Focus

1. Phone photo stored sideways with an EXIF rotation tag → the service must rotate it first (test in Task 2).
2. A photo that is not a potato leaf → `unsure`, not a confident disease (threshold test in Task 7, real check in Task 9).
3. An upload that is not an image (PDF, empty file) → HTTP 400 with a message, not a 500 (test in Task 7).
4. PNG with transparency or a greyscale photo → treated as RGB (test in Task 2).
5. Training and serving preparing images differently, so the deployed model sees different numbers than in training → parity tests in Tasks 2 and 6.

---

### Task 0: Repo and environment

**Files:**
- Create: `~/Projects/potato-plant-checker/` with `pyproject.toml`, `.python-version`, `.gitignore`, `README.md` (stub), `docs/design.md`

- [ ] **Step 1:** Create the folder, `git init`, `uv init --python 3.12`. Keep it outside iCloud (the HW9 venv problems came from iCloud offloading).
- [ ] **Step 2:** `uv add fastapi uvicorn onnxruntime pillow numpy python-multipart` (service deps), then `uv add --dev torch torchvision onnx pandas scikit-learn matplotlib seaborn jupyter pytest httpx`.
- [ ] **Step 3:** `.gitignore`: `.venv/`, `data/`, `*.zip`, `.ipynb_checkpoints/`, `__pycache__/`, `.DS_Store`.
- [ ] **Step 4:** Copy the spec to `docs/design.md`.
- [ ] **Step 5: Verify:** `uv run python -c "import torch, torchvision, onnxruntime; print(torch.__version__)"` works. Locally torch is used only for tests and the CPU parity checks. `uv run pytest` runs (no tests yet is fine).
- [ ] **Step 6:** Create the public GitHub repo, push the first commit. (Colab clones it, so it must be public.)
- [ ] **Step 7: Colab check.** Install the "Google Colab" extension in VS Code (plus the Jupyter extension). Make a scratch notebook outside the repo, choose **Select Kernel → Colab → New Colab Server**, pick a T4 GPU runtime, sign in. Check:
  - `!nvidia-smi` shows a T4, and `import torch; torch.cuda.is_available()` is `True`.
  - `!git clone https://github.com/<you>/potato-plant-checker.git` works.
  - **The way back:** write a small dummy file on the runtime and get it onto the Mac. First try the extension's "Mount Google Drive to Server" command (write the file into Drive, download it from drive.google.com). If that doesn't work in your version of the extension, the fallback is to open the same notebook in browser Colab (colab.research.google.com), where `google.colab.files.download()` works. Write down which route works. Task 6 uses it for the model files.
  - **Result (6 Dec):** T4 works. Way back: Colab sidebar → **Contents** → right-click the file → **Download...** (no Drive needed). Way in: right-click a file in the VS Code Explorer → **Upload to Colab**. Fixes needed: choose GPU → T4 when creating the server; Developer: Reload Window after removing a server; keep the Jupyter and Colab extensions updated.
- [ ] **Step 8:** Message the contact: ask for 30 to 50 potato plant photos taken as he normally would, each with his own label (healthy, early blight, late blight, pest, or "not sure"), and whether the photos can be shown publicly.

### Task 1: Download and prepare data

**Files:**
- Create: `download_data.py`, `prepare_data.py`, `tests/test_prepare_data.py`
- Output (not committed): `data/raw/tanzania/...`, `data/raw/indonesia/...`, `data/processed/...`, `data/manifest.csv`

**Interfaces:**
- Produces: `data/manifest.csv` with columns `processed_path, label, source, split` (`source` is `tanzania` or `indonesia`; `split` is `train`, `val` or `test`).
- `CLASS_MAP: dict[tuple[str, str], str]` mapping `(source, folder_name)` to label.
- `build_manifest(raw_dir: Path, per_class_tanzania: int = 1000, seed: int = 42) -> pd.DataFrame` (columns `path, label, source`)
- `assign_splits(df: pd.DataFrame, seed: int = 42) -> pd.DataFrame` (adds `split`)
- `resize_all(df: pd.DataFrame, out_dir: Path, size: int = 256) -> pd.DataFrame` (adds `processed_path`)

- [ ] **Step 1:** `download_data.py` downloads the three Zenodo zips from `https://zenodo.org/records/8286529/files/<name>.zip?download=1` into `data/raw/tanzania/` (7.2 GB) and unzips them. The Indonesian set is downloaded by hand from https://data.mendeley.com/datasets/ptz377bwb8/1 and unzipped into `data/raw/indonesia/`; the README says so.
- [ ] **Step 2:** Look inside the unzipped folders and write down the real folder names. Fill `CLASS_MAP` from them: Tanzania healthy / early blight / late blight; Indonesia Healthy → `healthy`, Phytophthora → `late_blight`, Pest → `pest`. Other Indonesian folders are skipped.
- [ ] **Step 3: Write the failing tests** (build a tiny fake `raw_dir` in `tmp_path` with small PIL images):

```python
def test_build_manifest_caps_tanzania_and_keeps_all_indonesia(fake_raw):
    df = build_manifest(fake_raw, per_class_tanzania=3)
    assert (df[df.source == "tanzania"].label.value_counts() == 3).all()
    assert set(df[df.source == "indonesia"].label) == {"healthy", "late_blight", "pest"}
    assert "nematode" not in set(df.label)

def test_build_manifest_is_reproducible(fake_raw):
    assert build_manifest(fake_raw, 3).equals(build_manifest(fake_raw, 3))

def test_assign_splits_proportions_and_no_overlap(manifest_100):
    df = assign_splits(manifest_100)
    assert set(df.split) == {"train", "val", "test"}
    assert abs((df.split == "train").mean() - 0.70) < 0.05
    assert df.path.is_unique

def test_resize_all_makes_256_rgb(fake_df, tmp_path):
    out = resize_all(fake_df, tmp_path)
    img = Image.open(out.processed_path.iloc[0])
    assert img.size == (256, 256) and img.mode == "RGB"
```

- [ ] **Step 4:** `uv run pytest tests/test_prepare_data.py -v` → FAIL (functions not defined).
- [ ] **Step 5:** Write the three functions. Splits: two calls to `train_test_split` with `stratify=label + "_" + source`. Resize: `exif_transpose`, RGB, `resize((256, 256))`, save as JPEG quality 90.
- [ ] **Step 6:** Tests → PASS.
- [ ] **Step 7:** Run `uv run python prepare_data.py`. Check: `data/manifest.csv` has 4,159 rows: healthy 1,201, early_blight 1,000, late_blight 1,347, pest 611. Check that `processed_path` values are relative (start with `data/processed/`).
- [ ] **Step 8: Data for Colab.** From the repo root, `zip -r processed.zip data/processed data/manifest.csv` (about 100 MB, not the 7.2 GB raw set). Upload it to Google Drive, share as "anyone with the link", note the file ID. The README lists this link as a shortcut for reviewers, next to the full download steps.
- [ ] **Step 9:** Commit `Add data download and preparation`.

### Task 2: Shared image preprocessing

**Files:**
- Create: `preprocess.py`, `tests/test_preprocess.py`

**Interfaces:**
- `IMAGE_SIZE = 224`, `MEAN`, `STD` (values in Global Constraints)
- `load_image(data: bytes) -> PIL.Image.Image` (EXIF rotate, RGB; raises `ValueError("not an image")` if Pillow cannot open it)
- `prepare_image(img: PIL.Image.Image) -> np.ndarray` shape `(1, 3, 224, 224)`, float32
- Used by: the notebook, `train.py` (Task 6) and `predict.py` (Task 7). It imports only Pillow and NumPy.

- [ ] **Step 1: Write the failing tests:**

```python
def test_prepare_image_shape_and_dtype():
    x = prepare_image(Image.new("RGB", (640, 480)))
    assert x.shape == (1, 3, 224, 224) and x.dtype == np.float32

def test_load_image_applies_exif_rotation():
    # 300x100 image saved with EXIF Orientation=6 (rotate 90) comes back 100x300
    assert load_image(sideways_jpeg_bytes()).size == (100, 300)

def test_load_image_rgba_and_greyscale_become_rgb():
    assert load_image(png_bytes(mode="RGBA")).mode == "RGB"
    assert load_image(png_bytes(mode="L")).mode == "RGB"

def test_load_image_rejects_non_image():
    with pytest.raises(ValueError):
        load_image(b"%PDF-1.4 not an image")

def test_matches_torchvision_eval_transform():
    img = Image.open(SAMPLE)  # any processed image
    tv = T.Compose([T.Resize((224, 224)), T.ToTensor(), T.Normalize(MEAN, STD)])
    np.testing.assert_allclose(prepare_image(img)[0], tv(img).numpy(), atol=2e-2)
```

- [ ] **Step 2:** Run → FAIL.
- [ ] **Step 3:** Write `load_image` and `prepare_image` (resize with bilinear, as in HW9's `prepare_image`).
- [ ] **Step 4:** Run → PASS. The last test proves training and serving see the same numbers.
- [ ] **Step 5:** Commit `Add shared image preprocessing`.

### Task 3: EDA in the notebook

**Files:**
- Create: `notebook.ipynb` (sections: Problem, Data, EDA)

- [ ] **Step 1:** Problem section: who uses it (field scout in Limpopo), what it answers, why field photos, the two datasets with citations.
- [ ] **Step 2:** Load `data/manifest.csv`. Table and bar chart of counts per label × source and per split.
- [ ] **Step 3:** A grid of 4 sample images per label × source. Write down what you see: do Tanzanian and Indonesian photos look different (distance, background, light)? This sets up Task 5.
- [ ] **Step 4:** Image stats from the raw files: width/height distribution per source, mean brightness per class and source.
  - **Decision (17 Dec):** raw photos exist only on the Mac, but Task 4 runs this notebook on Colab. Wrap these cells in `if Path("data/raw").exists(): ... else: print("Skipped: raw photos are only on the Mac")`. Their output stays saved from the Mac run, and "restart and run all" still works on Colab. The Colab setup cell goes at the top of the notebook (Task 4), guarded so it only runs on Colab.
- [ ] **Step 5:** Note the class imbalance (pest 611 vs late_blight 1,347) and how you will handle it (class weights in the loss, macro F1 as metric).
- [ ] **Step 6: Verify:** "Restart and run all" works with no errors. Commit `Add EDA`.

### Task 4: Model experiments and tuning

**Files:**
- Modify: `notebook.ipynb` (section: Models)

**Interfaces:**
- Consumes: `prepare_image`, `MEAN`, `STD` (Task 2); `data/manifest.csv` (Task 1).
- Produces: the chosen settings, written at the end of the section as one dict: `arch`, `inner_size`, `dropout`, `learning_rate`, `augment`, `epochs`, `image_size`. Task 6 copies these.

**Runs on:** Colab T4 GPU. Tasks 3 and 5 run locally in the same notebook. The notebook is the file on your Mac, so outputs and charts are saved in it whichever kernel ran them.

- [ ] **Step 0: Colab setup cell** at the top of the Models section. It does nothing when run locally:

```python
try:
    import google.colab  # noqa: F401
    IN_COLAB = True
except ImportError:
    IN_COLAB = False

if IN_COLAB:
    !git clone -q https://github.com/<you>/potato-plant-checker.git
    %cd potato-plant-checker
    !pip install -q gdown onnx onnxruntime
    !gdown <FILE_ID> -O processed.zip && unzip -q processed.zip
```

  Push first (Colab clones the pushed `preprocess.py`). Switch the kernel to Colab, run this cell, and print `torch.__version__` and the device. Colab's torch version will differ from `uv.lock`. That's fine for training, but write both versions down for the README.
- [ ] **Step 1:** Dataset class that reads `processed_path` and label index from the manifest. Train transform: `RandomResizedCrop(224, scale=(0.7, 1.0))`, horizontal flip, small rotation, colour jitter. Val/test transform: the Task 2 eval transform. Device per Global Constraints (`cuda` on Colab). DataLoader `num_workers=2` on Colab.
- [ ] **Step 2:** Baseline: MobileNetV2 pretrained, backbone frozen, new `Linear(1280, n_classes)` head, `CrossEntropyLoss` with class weights, Adam. Record val accuracy and macro F1 per epoch.
- [ ] **Step 3:** Tune one thing at a time, as in Module 8, keeping the best each time: learning rate (0.0001, 0.001, 0.01), inner dense layer (none, 64, 256), dropout (0, 0.2, 0.5), augmentation on/off. Save each run's history to a dict and plot val macro F1.
- [ ] **Step 4:** Second model: ResNet18 with the best head settings. Compare on validation.
- [ ] **Step 5:** If time allows: unfreeze the last block of the best model with a 10× smaller learning rate.
- [ ] **Step 6:** Pick the final settings, write the dict. Evaluate once on the test set: macro F1, accuracy, confusion matrix, per-class report.
- [ ] **Step 7:** Save the test-set predictions (`processed_path`, `source`, true label, predicted label, probabilities) to `test_predictions.csv` and bring it home by the route from Task 0 Step 7. Task 5 reads it locally, so the leakage check needs no GPU.
- [ ] **Step 8: Verify:** restart and run all on the Colab kernel. Back on the local kernel, check that the Problem/Data/EDA cells still run. Commit `Add model experiments`.

### Task 5: Leakage check and final classes

**Files:**
- Modify: `notebook.ipynb` (section: Does the model read the dataset or the disease?)

**Runs on:** the Mac, from `test_predictions.csv` (Task 4 Step 7). Only the retrain in Step 3 (if pest is dropped) goes back to Colab.

- [ ] **Step 1:** On the test set, for `healthy` and `late_blight` photos, compute the share predicted `pest`, separately for `source == "indonesia"` and `source == "tanzania"`.
- [ ] **Step 2:** Also report test macro F1 per source.
- [ ] **Step 3:** Apply the rule: Indonesian non-pest predicted `pest` > 10% → drop the pest class (filter it out of the manifest, retrain with 3 classes) and write the finding up. Otherwise keep 4 classes. Write the decision and the numbers in a markdown cell.
- [ ] **Step 4:** Commit `Add leakage check`.

### Task 6: `train.py` and ONNX export

**Files:**
- Create: `train.py`, `tests/test_onnx_parity.py`
- Output (committed): `model/potato_checker.onnx`, `model/classes.json`

**Interfaces:**
- Consumes: settings dict from Task 4, class list from Task 5, `MEAN`/`STD` from Task 2.
- `build_model(arch: str, n_classes: int, inner_size: int, dropout: float) -> torch.nn.Module`
- `main() -> None`: trains on train+val with the final settings, prints test macro F1, exports ONNX (input name `input`, output name `logits`, opset 17, dynamic batch axis), writes `classes.json` (the class list in model order).

- [ ] **Step 1:** Copy the notebook code into `train.py` (settings as constants at the top, seed 42).
- [ ] **Step 2: Write the failing test:**

```python
def test_onnx_matches_pytorch():
    model = build_model("mobilenet_v2", 4, 0, 0.0).eval()
    x = np.random.default_rng(42).random((1, 3, 224, 224), dtype=np.float32)
    path = export_onnx(model, tmp_path / "m.onnx")
    sess = ort.InferenceSession(str(path))
    np.testing.assert_allclose(sess.run(None, {"input": x})[0],
                               model(torch.from_numpy(x)).detach().numpy(), atol=1e-4)
```

  This adds `export_onnx(model: torch.nn.Module, path: Path) -> Path` to `train.py`.
- [ ] **Step 3:** Run locally (`uv run pytest tests/test_onnx_parity.py`, CPU is fine for one random image) → FAIL, write `export_onnx`, run → PASS.
- [ ] **Step 4:** Commit and push `train.py`. On Colab (same setup cell as Task 4 Step 0, in a small `colab_train.ipynb` or the notebook's last cell): `git pull`, then `!python train.py`. Check: the test macro F1 is close to the notebook's (within about 0.02), and both files exist in `model/`.
- [ ] **Step 5:** Bring `model/potato_checker.onnx` and `model/classes.json` to the Mac by the route from Task 0 Step 7, into the repo's `model/` folder.
- [ ] **Step 6: Verify locally:** before leaving Colab, run the first 20 test images through the exported ONNX file (`load_image` → `prepare_image` → session) and print the labels and top probabilities. Do the same on the Mac with the downloaded file. They should match (probabilities within about 1e-4). This proves the file survived the trip and the Mac's onnxruntime agrees with Colab's.
- [ ] **Step 7:** Commit `Add training script and ONNX model`.

### Task 7: FastAPI service

**Files:**
- Create: `predict.py`, `tests/test_predict.py`

**Interfaces:**
- Consumes: `load_image`, `prepare_image` (Task 2); `model/potato_checker.onnx`, `model/classes.json` (Task 6).
- `classify(logits: np.ndarray, classes: list[str], threshold: float = 0.6) -> dict` → `{"label": str, "confidence": float, "probabilities": {class: float}}`; softmax inside; `label` is `"unsure"` when the top probability < threshold.
- `app = FastAPI()`; `POST /predict` (field `file`, `UploadFile`); `GET /health`.

- [ ] **Step 1: Write the failing tests:**

```python
def test_classify_confident():
    out = classify(np.array([[0.0, 5.0, 0.0, 0.0]]), CLASSES)
    assert out["label"] == "early_blight" and out["confidence"] > 0.9
    assert abs(sum(out["probabilities"].values()) - 1) < 1e-6

def test_classify_unsure_when_flat():
    assert classify(np.zeros((1, 4)), CLASSES)["label"] == "unsure"

def test_health():
    assert client.get("/health").json() == {"status": "ok"}

def test_predict_returns_known_label():
    r = client.post("/predict", files={"file": ("leaf.jpg", jpeg_bytes(), "image/jpeg")})
    assert r.status_code == 200
    assert r.json()["label"] in CLASSES + ["unsure"]

def test_predict_rejects_non_image():
    r = client.post("/predict", files={"file": ("x.pdf", b"%PDF-1.4", "application/pdf")})
    assert r.status_code == 400
```

- [ ] **Step 2:** Run → FAIL.
- [ ] **Step 3:** Write `predict.py`: load the session and classes once at start-up; `/predict` reads bytes → `load_image` (catch `ValueError` → `HTTPException(400, "Upload a JPEG or PNG photo")`) → `prepare_image` → session → `classify`.
- [ ] **Step 4:** Run → PASS. Then `uv run uvicorn predict:app --port 9696` and upload a test photo through `http://localhost:9696/docs`.
- [ ] **Step 5:** Commit `Add prediction service`.

### Task 8: Docker and Render

**Files:**
- Create: `Dockerfile`, `render.yaml`, `images/` (screenshots)

- [ ] **Step 1:** `Dockerfile` in the midterm style: `python:3.12-slim-bookworm`, uv binary, `uv sync --locked --no-dev`, copy `predict.py preprocess.py model/`, port 9696, uvicorn entrypoint. No torch in the image (dev group only).
- [ ] **Step 2: Verify:** `docker build -t potato-checker .` then `docker run -p 9696:9696 potato-checker`; `curl -F "file=@sample.jpg" localhost:9696/predict` returns JSON. Check the image size (`docker images`); it should be well under 1 GB. (If Docker DNS fails, use `--dns 1.1.1.1` as in HW9.)
- [ ] **Step 3:** `render.yaml` as in the midterm; deploy; call `/health` and `/predict` on the Render URL. Screenshot the `/docs` upload and the response into `images/`.
- [ ] **Step 4:** Commit `Add Docker and Render deployment`.

### Task 9: South African check, README, submit

**Files:**
- Modify: `notebook.ipynb` (section: South African photos), `README.md`

- [ ] **Step 1:** Put the contact's photos in `data/local_test/<his label>/` (not committed). In the notebook, run them through `predict.py`'s path (`load_image` → `prepare_image` → ONNX → `classify`). Report accuracy, the confusion with his labels, and the share of `unsure`. Show a few examples with predictions. Be honest if it does badly: that is a finding.
- [ ] **Step 2:** README: problem and who it is for, datasets with citations and download steps, EDA summary, model comparison table, leakage check result, South African result, how to run (uv, train, tests, Docker), the Render URL and screenshots, limitations (no SA training data, not advice). Training section: "Trained on a Colab T4 GPU (torch version X). `train.py` also runs on CUDA, Apple MPS or CPU (slower)." Give both data routes: full download plus `prepare_data.py`, or the `processed.zip` shortcut.
- [ ] **Step 3: Verify like a peer reviewer:** clone the repo into a fresh folder, follow only the README: `uv sync`, `uv run pytest`, download data, `prepare_data.py`, `train.py` (on Colab, or locally for 1 epoch to prove it runs), Docker run. Fix anything that breaks.
- [ ] **Step 4:** Commit and push. Submit the repo link and commit hash at https://courses.datatalks.club/ml-zoomcamp-2026/project/capstone1 by Sat 2 Jan.
- [ ] **Step 5:** Peer reviews (3) by Mon 11 Jan.
