# Potato Plant Checker

Upload a phone photo of a potato plant and get back what is probably wrong with it:
**healthy**, **early blight**, **late blight**, or **unsure** when the model is not confident.

- **Live service:** https://potato-plant-checker.onrender.com/docs
- **Results:** test macro F1 **0.968** (3 classes). A planned 4th class, pest damage, was dropped
  after a leakage check showed the model was partly recognising the dataset instead of the damage.
- ML Zoomcamp 2026, capstone 1.

---

## 1. Problem

Potato farmers in Limpopo, South Africa, regularly find problems in the field: early blight, late
blight or pest damage. When they do, someone takes a photo with a phone and sends it to an expert,
who has to judge the plant from that photo or drive a long way to look at it. By the time anyone
acts, it can be too late.

This project is a first step towards a quick answer in the field: a web service that takes the same
kind of phone photo and says which problem is most likely, with a confidence. Below 60% confidence it
answers "unsure" instead of guessing.

What it is **not**: it gives no treatment or spray advice and is not a diagnosis. It names a likely
problem so a person can decide what to check next.

**Why field photos?** Most public potato datasets (such as PlantVillage) are single leaves on a plain
background in a lab. A model trained on those does poorly on real photos with soil, other leaves,
hands and sunlight. This project only uses photos taken in the field with smartphones.

---

## 2. Data

Two public field datasets, both licensed **CC BY 4.0**:

| Dataset | Where | Used | Labels used |
| :-- | :-- | :-- | :-- |
| Irish potato imagery (Laizer et al.) | Southern Highlands, Tanzania | 1,000 random photos per class (seed 42) out of 58,709 | healthy, early blight, late blight |
| Potato leaf disease in uncontrolled environment (Shabrina et al.) | Indonesia | all photos of 3 classes | healthy, late blight (*Phytophthora*), pest |

Working set: **4,159 photos** (healthy 1,201, early blight 1,000, late blight 1,347, pest 611),
resized once to 256×256. Split 70 / 15 / 15 into train / validation / test (2,911 / 624 / 624),
stratified on label **and** source, seed 42.

The Indonesian classes Fungi, Virus, Bacteria and Nematode were not used for training (Fungi is not
confirmed to be early blight). They are used later as a test of plant problems the model does not know.

### Getting the data

**Shortcut (recommended for reviewers):** the prepared images and manifest
(87 MB) are at [processed.zip](https://drive.google.com/file/d/1KSpUye31oShGUBDD8P7Bn4KpYoON6p-g/view?usp=sharing).
Unzip it in the repo root:

    uv run --with gdown gdown 1KSpUye31oShGUBDD8P7Bn4KpYoON6p-g -O processed.zip
    unzip -q processed.zip

This gives `data/processed/` and `data/manifest.csv` and skips both downloads (about 8 GB) and
`prepare_data.py`. It is enough for the tests, `train.py`, the service and most of the notebook
(see [What runs with which data](#what-runs-with-which-data)).

**Full route:** download both datasets, then prepare them.

**1. Tanzania potato photos** (early blight, late blight, healthy). About 7.2 GB, from Zenodo record 8286529:

    uv run python download_data.py

This downloads three zips into `data/raw/tanzania/` and unzips them. It is slow (Zenodo can be
under 1 MB/s), so keep your computer awake. On a Mac: `caffeinate -i uv run python download_data.py`.
If it is interrupted, run it again: finished zips are skipped.

**2. Indonesian potato photos** (Pest, Phytopthora, Healthy). About 0.8 GB, manual download:

1. Open https://data.mendeley.com/datasets/ptz377bwb8/1 and click **Download All**.
2. Unzip it.
3. Move the folder so the class folders are directly inside `data/raw/indonesia/`
   (for example `data/raw/indonesia/Pest/`).

Expected layout:

    data/raw/
    ├── tanzania/   earlyblt/, lateblt/, healthy/
    └── indonesia/  Bacteria/, Fungi/, Healthy/, Nematode/, Pest/, Phytopthora/, Virus/

**3. Prepare:** sample, split and resize into `data/processed/` and `data/manifest.csv`:

    uv run python prepare_data.py

### Citations

- Tanzania: Laizer, H., Mduma, N., Machuve, D., Lyimo, T., Babirye, C., Swai, J., & Siwingwa, A. (2023). *Irish Potato Imagery Dataset for Early Detection of Crop Diseases* (Version 01) [Data set]. Zenodo. https://doi.org/10.5281/zenodo.8286529
- Indonesia: Shabrina, N. H., Indarti, S., Maharani, R., Kristiyanti, D. A., Irmawati, Prastomo, N., & M, T. A. (2023). *Potato Leaf Disease Dataset in Uncontrolled Environment* (V1) [Data set]. Mendeley Data. https://doi.org/10.17632/ptz377bwb8.1

The photos were resized, rotated upright (EXIF) and converted to RGB; see `data/CREDITS.txt` in the zip.

---

## 3. EDA summary

Full analysis in [`notebook.ipynb`](notebook.ipynb), sections 2 and 3.

- **Two classes come from one source only.** All early blight photos are Tanzanian, all pest photos
  Indonesian. Healthy and late blight come from both. This is the main risk in the project (section 5).
- **Brightness differs by source, not by disease.** Tanzanian photos average 146 (out of 255),
  Indonesian photos 130; within each source the classes are almost equally bright.
- **Framing and size differ by source.** Tanzanian photos are close-ups of a single leaf, mostly
  1000×750 or 750×1000; Indonesian photos are 1500×1500, vary in distance and often show plastic
  mulch film or a hand.
- **The classes are unbalanced** (pest 611 vs late blight 1,347). Handled with class weights in the
  loss and macro F1 as the main metric.

---

## 4. Models and tuning

PyTorch transfer learning with a frozen ImageNet backbone and a new classification head, tuned one
setting at a time as in Module 8. Validation macro F1, mean of epochs 7 to 10, 4 classes:

| Experiment | Options (val macro F1) | Chosen |
| :-- | :-- | :-- |
| Learning rate | 0.0001 (0.847), 0.001 (0.916), **0.01 (0.929)** | 0.01 |
| Inner dense layer | **none (0.929)**, 64 (0.929, unstable), 256 (0.926) | none |
| Dropout | **0 (0.929)**, 0.2 (0.913), 0.5 (0.911) | 0 |
| Augmentation | **on (0.929)**, off (0.936) | on, see below |
| Architecture | **MobileNetV2 (0.929)**, ResNet18 (0.897; 0.892 with lr 0.001) | MobileNetV2 |

**Augmentation** (random crop, flip, rotation, colour jitter) scored slightly lower on validation, but
the gap is about 4 of 624 photos from one seed. It was kept because the validation photos come from
the same two datasets as training, so they cannot show what augmentation is for: photos taken
differently, and less reliance on source clues such as brightness.

**Final settings:** MobileNetV2, frozen backbone, no inner layer, dropout 0, Adam with lr 0.01,
augmentation on, 10 epochs, input 224×224, class weights in the loss.

---

## 5. Does the model read the dataset or the disease?

Because every pest photo is Indonesian, a model could learn "Indonesian-looking photo → pest" instead
of the pest damage itself. Before training, the design fixed a rule: **if more than 10% of Indonesian
healthy and late blight test photos are predicted "pest", the pest class is dropped.**

| Test photos (true healthy or late blight) | Photos | Called pest | Share |
| :-- | --: | --: | --: |
| Indonesian | 82 | 16 | **19.5%** |
| Tanzanian | 300 | 1 | 0.3% |

Same diseases, different source, 60 times the rate. Even with 82 photos (rough 95% interval 12% to
29%) this is above the rule, so **pest was dropped and the final model has 3 classes.**

| Model | Test macro F1 | Indonesian photos | Tanzanian photos |
| :-- | --: | --: | --: |
| 4 classes (with pest) | 0.922 | 0.788 | 0.987 |
| **3 classes** | **0.960** | **0.960** | **0.960** |

Without pest, the gap between the sources disappears. The mirror check for early blight (only
Tanzanian) was clean: 1 of 300 Tanzanian healthy and late blight photos was called early blight.
Pest detection would need pest photos from more than one source.

---

## 6. Results

The final model is trained by `train.py` on train + validation (3,016 photos) and tested once on the
532 test photos:

- **Test macro F1 0.968.** The exported ONNX file, run through the service's own preprocessing,
  gives the same 0.968.
- **Check A:** on 1,500 Tanzanian photos that were never in the manifest (500 per class), accuracy
  0.969 and macro F1 0.974, with 1.2% unsure. The test score was not luck from one small test set.
- **Weak spot:** early blight is sometimes called late blight (both show brown lesions), usually with
  high confidence.

---

## 7. Real-world check and limitations

**South African photos.** A contact in Limpopo sent 18 phone photos, taken as she normally would. They
were never used for training or tuning and are not in the repo. The model
calls 14 of them late blight (mostly 0.95 to 1.00 confidence), 1 healthy, 1 early blight and 2 unsure.
His labels are still pending, so this is a qualitative check, not an accuracy score. Several photos
show whole plants, stem bases or tubers, which the model has never seen, and some seem to show pest
damage.

**Known limits:**

- **It cannot recognise pest damage.** Of 92 pest test photos, only 7% get "unsure"; the rest are
  called late blight (47) or healthy (39) with confidence. A pest-damaged plant may be called healthy.
- **It does not say "I don't know" for other problems.** Of 1,917 Indonesian photos with bacteria,
  fungi, nematode or virus problems (**Check B**), 73% are called late blight, 20% healthy and only 5%
  unsure. A softmax model spreads 100% over the classes it knows, so the 0.6 threshold does not catch
  problems outside them. For the same reason the South African answers above cannot be read as "these
  plants have late blight".
- **It was trained on leaf close-ups.** Whole plants, stem bases and tubers get confident but
  unreliable answers. Close-ups of single leaves work best.
- **No South African training data.** Both datasets are from Tanzania and Indonesia.
- **Not advice.** It names a likely problem; it does not tell anyone what to do.

---

## 8. How to run it

Needs Python 3.12, [uv](https://docs.astral.sh/uv/) and (for the container) Docker.

```bash
git clone https://github.com/Rpvermaak/potato-plant-checker.git
cd potato-plant-checker
uv sync                                  # all dependencies from uv.lock, incl. the dev group
uv run pytest                            # 17 tests (1 is skipped until you have the data)

`uv sync` creates a virtual environment in `.venv/` with the exact versions from `uv.lock`.
Either put `uv run` in front of each command (as below), or activate the environment once:

    source .venv/bin/activate        # macOS / Linux
    .venv\Scripts\activate           # Windows

and then run the commands without `uv run` (for example `pytest`, `python train.py`).
```

Then get the data (see [Getting the data](#getting-the-data)) and:

```bash
uv run python train.py                   # trains, prints test macro F1, writes model/
uv run uvicorn predict:app --port 9696   # then open http://localhost:9696/docs

**The notebook:** `uv run jupyter lab notebook.ipynb` (or open it in VS Code and pick the `.venv`
kernel). "Restart and run all" re-runs every experiment: 16 training runs of 10 epochs, a few minutes
each on a GPU or Apple MPS, much longer on CPU. All outputs are saved in the notebook, so you can
also just read it on GitHub.
```

`train.py` writes `model/potato_checker.onnx` and `model/classes.json`. Both are already committed,
so the service runs without training.

**Where it was trained:** an Apple M3 Mac (torch 2.15.0, MPS). `train.py` picks CUDA, MPS or
CPU automatically; on CPU it is slower but works. The tuning experiments were first explored on a
Colab T4 GPU (torch 2.14.1) and then re-run on the Mac, so all numbers in the notebook come from one
machine. Seeds are fixed (42); "restart and run all" on the Mac reproduces every number.

**Dependencies:** `pyproject.toml` and `uv.lock`. The service needs only fastapi, uvicorn, onnxruntime,
pillow, numpy and python-multipart. PyTorch, the notebook tools and pytest are in the dev group, so the
service image has no PyTorch.

### What runs with which data

| Part | `processed.zip` | Full download |
| :-- | :-- | :-- |
| Tests, `train.py`, the service | yes | yes |
| Notebook sections 1 to 6 | yes (the image size cell is skipped) | yes |
| Notebook section 7 (South African photos) | skipped | skipped (photos not public) |
| Notebook section 8 (Checks A and B) | skipped | yes |

Skipped cells print a message instead of failing, and their saved output stays visible in the notebook.

---

## 9. Docker

```bash
docker build -t potato-checker .
docker run -p 9696:9696 potato-checker
```

In a second terminal:

```bash
curl http://localhost:9696/health
curl -F "file=@data/processed/tanzania/lateblt/lateblt389.jpg" http://localhost:9696/predict
```

The image is `python:3.12-slim-bookworm` with uv, installs only the service dependencies
(`uv sync --locked --no-dev`) and copies `predict.py`, `preprocess.py` and `model/`. Size: 488 MB.

---

## 10. Cloud deployment

Deployed on [Render](https://render.com) (free plan, Docker) from [`render.yaml`](render.yaml):

**https://potato-plant-checker.onrender.com/docs**

The free plan sleeps after about 15 minutes without requests; the first request then takes up to a
minute. Upload a photo on the `/docs` page (**POST /predict** → **Try it out** → choose a file →
**Execute**), or:

```bash
curl https://potato-plant-checker.onrender.com/health
curl -F "file=@data/processed/tanzania/lateblt/lateblt389.jpg" https://potato-plant-checker.onrender.com/predict
```

To deploy your own copy: fork the repo, then in Render choose **New → Blueprint** and select the fork.

![Upload form on the live /docs page](images/render_docs_upload.png)

![Response from the live service](images/render_response.png)

---

## 11. API

**`POST /predict`**: multipart upload, field `file` (JPEG or PNG, any size; phone rotation is applied).

```json
{
  "label": "late_blight",
  "confidence": 0.981,
  "probabilities": {"healthy": 0.0, "early_blight": 0.019, "late_blight": 0.981}
}
```

`label` is `"unsure"` when the top probability is below 0.6. A file that is not an image gets
HTTP 400 `{"detail": "Upload a JPEG or PNG photo"}`.

**`GET /health`** → `{"status": "ok"}`

---

## 12. Project structure

| File | What it does |
| :-- | :-- |
| `notebook.ipynb` | Problem, data, EDA, model experiments, leakage check, real-world checks |
| `download_data.py` | Downloads the Tanzanian dataset from Zenodo |
| `prepare_data.py` | Samples, splits and resizes the photos; writes `data/manifest.csv` |
| `preprocess.py` | Shared image preparation (EXIF rotation, RGB, resize, normalise), used by training and the service |
| `train.py` | Trains the final model and exports `model/potato_checker.onnx` and `model/classes.json` |
| `predict.py` | FastAPI service: `/predict` and `/health` |
| `tests/` | 17 tests: data preparation, preprocessing, ONNX parity, the service |
| `Dockerfile`, `.dockerignore`, `render.yaml` | Container and cloud deployment |
| `test_predictions.csv`, `test_predictions_3class.csv` | Test-set predictions of the 4- and 3-class models (used by the leakage check) |
| `results_*.json` | Validation scores per epoch for each tuning experiment |
| `images/` | Screenshots of the deployed service |
| `docs/design.md`, `docs/plan.md` | Design and build plan |

---

## 13. Credits

- Datasets: Laizer et al. (Tanzania) and Shabrina et al. (Indonesia), CC BY 4.0, see [Citations](#citations).
- [ML Zoomcamp](https://github.com/DataTalksClub/machine-learning-zoomcamp) by DataTalks.Club.
- Thanks to a contact in Limpopo for the field photos.
