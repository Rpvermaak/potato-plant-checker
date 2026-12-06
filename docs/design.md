 # Capstone 1: Potato Plant Checker — Design

Date: 2026-12-03. Status: draft for Ruben's approval.

## Intent

Someone who walks potato fields in Limpopo, South Africa, takes a phone photo of a potato plant and sends it (or uploads it). The service answers "what is probably wrong with this plant": healthy, early blight, late blight or pest damage, with a confidence. It is the ML Zoomcamp 2026 capstone 1, a first building block for VeldSentry (satellite crop monitoring for the same farms), and a portfolio piece for agriculture freelance work.

Ruben writes all the code. Claude guides, explains and reviews (teach mode, as in the midterm).

## Deadlines

- Submit: Mon 4 January 2027 (check the exact hour on the course submit page; the midterm closed at 23:00 UTC).
- Peer reviews (3): Mon 11 January 2027.
- HW9 is due Mon 7 December and comes first.

## Goals

- Image classifier with 4 classes: `healthy`, `early_blight`, `late_blight`, `pest`.
- Trained on field photos (not lab photos), from two public datasets.
- Web service: upload a photo, get the label, confidence and all class probabilities. It says `unsure` when the model is not confident.
- Meets every capstone criterion (16 points): problem description, EDA, several models with tuning, notebook exported to a training script, reproducible, deployed service, dependency management, Docker, cloud deployment with URL or screenshots.
- A real-world check: test the final model on photos from Ruben's contact in South Africa.

## Non-goals

- No treatment or spray advice. The service names a likely problem; it does not tell anyone what to do.
- No pest species, no virus, bacteria, nematode or fungi classes in v1.
- No Streamlit front end or VeldSentry integration in this capstone. The API is what VeldSentry can call later.
- No object detection or lesion localisation.

## Anti-goals (failure even if it "works")

- A high test score that comes from the model learning which dataset a photo is from, not the disease (see Data, leakage check).
- A confident wrong answer on a photo that is not a potato leaf (a dog, a tuber, a whole field). Low confidence must become `unsure`.
- Results that cannot be rerun by a peer reviewer.

## Data

Both datasets are CC BY 4.0; cite both in the README.

1. **Tanzania (core):** Laizer & Mduma, "Irish potato imagery dataset for detection of early and late blight diseases", Data in Brief 60:111549 (2025), Zenodo DOI 10.5281/zenodo.8286529. Smartphone photos from smallholder farms, Southern Highlands of Tanzania, labels checked by plant pathologists. Three zips, 7.2 GB in all: `healthy.zip` (20,438), `earlyblt.zip` (17,772), `lateblt.zip` (20,499).
2. **Indonesia (pest extension):** Shabrina et al., "A novel dataset of potato leaf disease in uncontrolled environment", Data in Brief 52:109955 (2023), Mendeley DOI 10.17632/ptz377bwb8.1. 3,076 smartphone field photos, 1500×1500. Classes used: Pest (611) → `pest`, Phytophthora (347) → `late_blight`, Healthy (201) → `healthy`. Not used: Fungi, Virus, Bacteria, Nematode (Fungi is not confirmed to be early blight, so it is left out rather than guessed).

**Subsample (Ruben's call, can be raised later):** 1,000 random images per Tanzania class (seed 42). Working set: healthy 1,201, early_blight 1,000, late_blight 1,347, pest 611 (4,159 images). All images resized once to 256×256 and saved to `data/processed/`, so the working set is small (about 100 MB) and quick to move to Colab, where training runs on a T4 GPU. Everything else runs on the MacBook Air.

**Split:** 70 / 15 / 15 train / validation / test, stratified on label and source together, seed 42.

**Leakage check (the pest decision):** all pest photos come from Indonesia. On the test set, measure how often Indonesian non-pest photos (healthy and late blight) are predicted `pest`, and compare with Tanzanian non-pest photos. Rule: if more than 10% of Indonesian non-pest test photos are predicted `pest`, the model is reading the source, not the disease; then ship the 3-class model (`healthy`, `early_blight`, `late_blight`) and report the pest experiment in the README as a finding.

**South African check:** Ruben asks his contact for 30 to 50 photos, each with the contact's own label. They are used only for a final evaluation in the notebook, never for training or tuning. They stay out of git unless the contact agrees.

## Approaches considered

1. Tanzania only: closest region, simplest, no pests.
2. Indonesia only: has pests, farthest region, small.
3. **Both, staged (chosen by Ruben, 2026-12-03):** Tanzania for the blights, Indonesian pest/healthy/late blight added, guarded by the leakage check with a fall-back to approach 1.

PlantVillage and the IEEE DataPort 6-class set were rejected: lab photos, and the IEEE set looks stitched from PlantVillage plus the Indonesian photos.

## Model (stays close to Module 8)

- PyTorch transfer learning. Base: MobileNetV2 (as in the course lab), compared with one other pretrained net (ResNet18) to meet "train multiple models".
- Tune as in Module 8: learning rate, size of an inner dense layer, dropout, augmentation, then a larger image size or partial unfreezing if time allows.
- Metric: macro F1 on the test set (classes are unbalanced), plus accuracy and a confusion matrix. Guide target, not a gate: macro F1 ≥ 0.85.
- Export the final model to ONNX, as in Module 9.

## Service

- FastAPI, served with uvicorn in Docker, model run with onnxruntime (no PyTorch in the service image).
- `POST /predict`: multipart upload of one image → `{"label", "confidence", "probabilities"}`. `label` is `unsure` when the top probability is below 0.6.
- `GET /health` → `{"status": "ok"}`.
- Phone photos: apply EXIF rotation, convert to RGB (PNG with alpha, greyscale), any size.
- Not an image → HTTP 400 with a clear message.

## Environment and deployment

- New repo `~/Projects/potato-plant-checker`, public on GitHub, uv with Python 3.12, same layout style as the midterm (`~/Projects/youtube-title-predictor`).
- Cloud: Render with Docker, as in the midterm (known to work, free tier). AWS Lambda (Module 9) is an optional extra, not planned.

## Left to the builder (Ruben, with Claude guiding)

Exact augmentation values, batch size, number of epochs, plot choices, README wording.
