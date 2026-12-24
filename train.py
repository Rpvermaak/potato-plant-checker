"""Train the final potato plant checker and export it to ONNX.

Run from the repo root:  uv run python train.py
Needs data/manifest.csv and data/processed/ (see README).
Writes model/potato_checker.onnx and model/classes.json.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision.transforms as T
from PIL import Image
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset
from torchvision import models

from preprocess import IMAGE_SIZE, MEAN, STD

# 2. Hyperparameters and settings
SEED = 42
CLASSES = ["healthy", "early_blight", "late_blight"] # pest dropped after the leakage check
ARCH = "mobilenet_v2"
INNER_SIZE = 0
DROPOUT = 0.0
LEARNING_RATE = 0.01
EPOCHS = 10
BATCH_SIZE = 32
NUM_WORKERS = 0



MANIFEST = Path("data/manifest.csv")
MODEL_DIR = Path("model")

CLASS_TO_IDX = {name: i for i, name in enumerate(CLASSES)}
DEVICE = (
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)

# 3. Data transforms: train_transform for augmentation, eval_transform for evaluation
train_transform = T.Compose([
    T.RandomResizedCrop(IMAGE_SIZE, scale=(0.7, 1.0)),
    T.RandomHorizontalFlip(),
    T.RandomRotation(15),
    T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    T.ToTensor(),
    T.Normalize(MEAN, STD),
])

# Test: always the same, identical to prepare_image (Task 2).
eval_transform = T.Compose([
    T.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    T.ToTensor(),
    T.Normalize(MEAN, STD),
])

class PotatoDataset(Dataset):
    def __init__(self, df, transform):
        self.paths = df["processed_path"].tolist()
        self.labels = [CLASS_TO_IDX[label] for label in df["label"]]
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        return self.transform(img), self.labels[i]

# Model building function
def build_model(arch: str, n_classes: int, inner_size: int, dropout: float) -> nn.Module:
    """Pretrained backbone, frozen, with a new head for n_classes."""
    if arch != "mobilenet_v2":
        raise ValueError(f"unknown arch: {arch}")
    model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
    for p in model.features.parameters():
        p.requires_grad = False                      # freeze the backbone

    in_features = 1280                               # what MobileNetV2's backbone outputs
    layers = []
    if inner_size:
        layers += [nn.Linear(in_features, inner_size), nn.ReLU()]
        in_features = inner_size
    layers += [nn.Dropout(dropout), nn.Linear(in_features, n_classes)]
    model.classifier = nn.Sequential(*layers)
    return model

# 5. Training
def train_model(model, loader, criterion, learning_rate, epochs):
    """Train the head only; the frozen backbone keeps its BatchNorm statistics."""
    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad], lr=learning_rate
    )
    for epoch in range(1, epochs + 1):
        model.train()
        for m in model.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()               # frozen backbone: keep its BatchNorm statistics fixed
        total_loss = 0.0
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(y)
        print(f"epoch {epoch:2d}  train loss {total_loss / len(loader.dataset):.4f}")
    return model

#  6. Evaluation
def evaluate(model, loader):
    """Macro F1 on a loader (used once, on the test set)."""
    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for x, y in loader:
            preds += model(x.to(DEVICE)).argmax(dim=1).cpu().tolist()
            trues += y.tolist()
    return f1_score(trues, preds, average="macro")

# 7. ONNX export
def export_onnx(model: nn.Module, path: Path) -> Path:
    """Export the model to one ONNX file: input 'input', output 'logits', any batch size."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    model = model.to("cpu").eval()
    dummy = torch.zeros(1, 3, IMAGE_SIZE, IMAGE_SIZE)     # shape example; values don't matter
    torch.onnx.export(
        model,
        (dummy,),
        str(path),
        dynamo=False,          # classic exporter: needs no extra package, writes a single file
        input_names=["input"],
        output_names=["logits"],
        opset_version=17,
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
    )
    return path

# 8. Main
def main() -> None:
    torch.manual_seed(SEED)
    df = pd.read_csv(MANIFEST)
    df = df[df["label"].isin(CLASSES)]                     #
    full_train_df = df[df["split"].isin(["train", "val"])]  # tuning is done: use val for training too
    test_df = df[df["split"] == "test"]

    train_ds = PotatoDataset(full_train_df, train_transform)
    test_ds = PotatoDataset(test_df, eval_transform)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)
    print(f"device {DEVICE} | train+val {len(train_ds)} | test {len(test_ds)}")

    # Class weights: rarer classes count more in the loss.
    counts = np.bincount(train_ds.labels, minlength=len(CLASSES))
    weights = len(train_ds.labels) / (len(CLASSES) * counts)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32).to(DEVICE))

    model = build_model(ARCH, len(CLASSES), INNER_SIZE, DROPOUT).to(DEVICE)
    train_model(model, train_loader, criterion, LEARNING_RATE, EPOCHS)

    print(f"test macro F1 {evaluate(model, test_loader):.3f}")

    onnx_path = export_onnx(model, MODEL_DIR / "potato_checker.onnx")
    (MODEL_DIR / "classes.json").write_text(json.dumps(CLASSES))
    print(f"saved {onnx_path} and {MODEL_DIR / 'classes.json'}")


if __name__ == "__main__":
    main()