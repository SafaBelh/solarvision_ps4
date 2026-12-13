"""Step 4 - DAMAGE CLASSIFIER: transfer learning with MobileNetV2 (same method as TP3).

Dataset : Kaggle "Solar Panel Images Clean and Faulty" (pythonafroz/solar-panel-images)
          6 classes: Bird-drop, Clean, Dusty, Electrical-damage, Physical-Damage, Snow-Covered
Model   : MobileNetV2 pre-trained on ImageNet (small and fast -> OK on CPU)
Training: phase 1 = backbone frozen, we only train the new 6-class head
          phase 2 = fine-tuning: we also unfreeze the last blocks with a small learning rate
Split   : 70% train / 15% validation / 15% test (stratified)
Domain adaptation: we also add the aerial crops made by make_aerial_dataset.py
          (already split train/val/test by panel) so the model knows what OUR drone images look like.

Run once:  python train_classifier.py      (~10 min on CPU)
Baseline:  python train_classifier.py --baseline
           same training WITHOUT our aerial crops (Kaggle only), still tested on the aerial
           test crops -> measures the domain gap. Saves data/metrics_baseline.json only.
"""
import json
import sys
from pathlib import Path

import kagglehub
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split
from torch import nn
from torchvision import models, transforms

import config

torch.manual_seed(42)
BASELINE = "--baseline" in sys.argv

# ---------------- 1. Data ----------------
dataset_path = Path(kagglehub.dataset_download("pythonafroz/solar-panel-images")) / "Faulty_solar_panel"
paths, labels = [], []
for label, name in enumerate(config.CLASSES):
    for p in (dataset_path / name).rglob("*"):
        if p.suffix.lower() in [".jpg", ".jpeg", ".png"]:
            paths.append(p)
            labels.append(label)
print("Images per class:", {c: labels.count(i) for i, c in enumerate(config.CLASSES)})

X_train, X_tmp, y_train, y_tmp = train_test_split(paths, labels, test_size=0.30, stratify=labels, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=42)

# + aerial crops from our own drone video (domain adaptation)
aerial = {"train": ([], []), "val": ([], []), "test": ([], [])}
for split, (xs, ys) in aerial.items():
    for label, name in enumerate(config.CLASSES):
        for p in sorted((config.DATA_DIR / "aerial_dataset" / split / name).glob("*.jpg")):
            xs.append(p)
            ys.append(label)
n_kaggle_test = len(X_test)
if not BASELINE:                                              # baseline = Kaggle images only
    X_train, y_train = X_train + aerial["train"][0], y_train + aerial["train"][1]
    X_val, y_val = X_val + aerial["val"][0], y_val + aerial["val"][1]
X_test, y_test = X_test + aerial["test"][0], y_test + aerial["test"][1]
print(f"Train {len(X_train)} | Val {len(X_val)} | Test {len(X_test)}  (of which aerial: "
      f"{len(aerial['train'][0])} / {len(aerial['val'][0])} / {len(aerial['test'][0])})")

NORMALIZE = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])   # ImageNet statistics
train_tf = transforms.Compose([
    transforms.RandomResizedCrop(config.IMG_SIZE, scale=(0.7, 1.0), ratio=(0.9, 1.1)),   # data augmentation
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(0.2, 0.2, 0.2),
    transforms.ToTensor(), NORMALIZE])
test_tf = transforms.Compose([
    transforms.Resize((config.IMG_SIZE, config.IMG_SIZE)),
    transforms.ToTensor(), NORMALIZE])


def load(paths):   # decode + resize every image once (faster epochs)
    out = []
    for p in paths:
        # every image is resized to a square (aerial crops are very wide; at inference
        # we also resize the whole panel crop to 224x224, so train and test look the same)
        img = Image.open(p).convert("RGB").resize((256, 256))
        out.append(img)
    return out


imgs_train, imgs_val, imgs_test = load(X_train), load(X_val), load(X_test)


class DS(torch.utils.data.Dataset):
    def __init__(self, imgs, labels, tf):
        self.imgs, self.labels, self.tf = imgs, labels, tf

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, i):
        return self.tf(self.imgs[i]), self.labels[i]


train_dl = torch.utils.data.DataLoader(DS(imgs_train, y_train, train_tf), batch_size=32, shuffle=True)
val_dl = torch.utils.data.DataLoader(DS(imgs_val, y_val, test_tf), batch_size=64)
test_dl = torch.utils.data.DataLoader(DS(imgs_test, y_test, test_tf), batch_size=64)

# ---------------- 2. Model ----------------
model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
for p in model.features.parameters():
    p.requires_grad = False                                   # freeze the backbone
model.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(model.last_channel, len(config.CLASSES)))


def predict(dl):
    model.eval()
    ys, ps = [], []
    with torch.no_grad():
        for x, y in dl:
            ps += model(x).argmax(1).tolist()
            ys += y.tolist()
    return ys, ps


def run(epochs, lr, history):
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    for ep in range(epochs):
        model.train()
        total, correct, loss_sum = 0, 0, 0.0
        for x, y in train_dl:
            opt.zero_grad()
            out = model(x)
            loss = loss_fn(out, y)
            loss.backward()
            opt.step()
            loss_sum += loss.item() * len(y)
            correct += (out.argmax(1) == y).sum().item()
            total += len(y)
        ys, ps = predict(val_dl)
        val_acc = sum(a == b for a, b in zip(ys, ps)) / len(ys)
        history.append({"loss": loss_sum / total, "train_acc": correct / total, "val_acc": val_acc})
        print(f"epoch {len(history):2d}  loss {loss_sum/total:.3f}  train_acc {correct/total:.3f}  val_acc {val_acc:.3f}")


history = []
print("--- Phase 1: train the head only ---")
run(epochs=8, lr=1e-3, history=history)
print("--- Phase 2: fine-tune the last blocks ---")
for p in model.features[-4:].parameters():
    p.requires_grad = True
run(epochs=6, lr=1e-4, history=history)

# ---------------- 3. Evaluation on the TEST set (never seen during training) ----------------
ys, ps = predict(test_dl)
report = classification_report(ys, ps, labels=range(len(config.CLASSES)), target_names=config.CLASSES,
                               output_dict=True, zero_division=0)
print(classification_report(ys, ps, labels=range(len(config.CLASSES)), target_names=config.CLASSES, zero_division=0))
acc = lambda a, b: sum(x == y for x, y in zip(a, b)) / max(1, len(a))
acc_kaggle = acc(ys[:n_kaggle_test], ps[:n_kaggle_test])          # ground-level close-ups
acc_aerial = acc(ys[n_kaggle_test:], ps[n_kaggle_test:])          # crops from our drone video
print(f"Test accuracy - Kaggle images: {acc_kaggle:.3f} | aerial crops: {acc_aerial:.3f}")

clean = config.CLASSES.index("Clean")
aerial_pairs = list(zip(ys[n_kaggle_test:], ps[n_kaggle_test:]))
false_alarm = sum(p != clean for y, p in aerial_pairs if y == clean) / max(1, sum(y == clean for y, _ in aerial_pairs))
print(f"Clean aerial panels predicted as damaged: {false_alarm:.1%}")

if BASELINE:
    (config.DATA_DIR / "metrics_baseline.json").write_text(json.dumps(
        {"test_accuracy_kaggle": acc_kaggle, "test_accuracy_aerial": acc_aerial,
         "aerial_clean_predicted_damaged": false_alarm}, indent=2))
    sys.exit()

ConfusionMatrixDisplay(confusion_matrix(ys, ps, labels=range(len(config.CLASSES))), display_labels=config.CLASSES).plot(xticks_rotation=45, cmap="Blues")
plt.title("Confusion matrix - test set")
plt.tight_layout()
plt.savefig(config.DATA_DIR / "confusion_matrix.png", dpi=120)

plt.figure()
plt.plot([h["train_acc"] for h in history], label="train")
plt.plot([h["val_acc"] for h in history], label="validation")
plt.axvline(7.5, color="gray", ls="--", label="start fine-tuning")
plt.xlabel("epoch"); plt.ylabel("accuracy"); plt.legend(); plt.title("Training curves")
plt.savefig(config.DATA_DIR / "training_curves.png", dpi=120)

torch.save(model.state_dict(), config.MODEL_FILE)
config.METRICS_FILE.write_text(json.dumps({"test_accuracy": report["accuracy"], "report": report,
                                           "test_accuracy_kaggle": acc_kaggle, "test_accuracy_aerial": acc_aerial,
                                           "aerial_clean_predicted_damaged": false_alarm, "history": history, "n_train": len(X_train),
                                           "n_val": len(X_val), "n_test": len(X_test)}, indent=2))
print("Saved model to", config.MODEL_FILE)
