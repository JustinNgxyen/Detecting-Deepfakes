import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

# ----------------------------------------------------------------------
# Settings you can tweak
# ----------------------------------------------------------------------
N_PER_CLASS = 4000      # images per class (raise if your laptop can handle it)
IMG_SIZE = 128          # 128 is fast on CPU; try 160 or 224 if you have time/GPU
BATCH_SIZE = 32
EPOCHS = 10
LR = 3e-4
USE_PRETRAINED = True   # False = your own small CNN (now with BatchNorm)
FREEZE_BACKBONE = False # True = only train the final layer (much faster, lower accuracy)
NUM_WORKERS = 2         # set to 0 if you hit multiprocessing errors on Windows
SEED = 42

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "DeepFakeDetection"
CHECKPOINT_PATH = BASE_DIR / "checkpoints" / "best_model.pth"
EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


# ----------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------
class DeepfakeDataset(Dataset):
    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, index):
        image = Image.open(self.image_paths[index]).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, torch.tensor(self.labels[index], dtype=torch.long)


def list_images(folder):
    return sorted(
        str(p) for p in folder.rglob("*")
        if p.is_file() and p.suffix.lower() in EXTENSIONS
    )


def build_loaders():
    real_images = list_images(DATA_PATH / "real")
    fake_images = list_images(DATA_PATH / "fake")

    random.seed(SEED)
    real_images = random.sample(real_images, min(N_PER_CLASS, len(real_images)))
    fake_images = random.sample(fake_images, min(N_PER_CLASS, len(fake_images)))

    image_paths = real_images + fake_images
    labels = [0] * len(real_images) + [1] * len(fake_images)  # real=0, fake=1
    print(f"Total: {len(image_paths)} | Real: {len(real_images)} | Fake: {len(fake_images)}")

    train_p, temp_p, train_l, temp_l = train_test_split(
        image_paths, labels, test_size=0.20, stratify=labels, random_state=SEED
    )
    val_p, test_p, val_l, test_l = train_test_split(
        temp_p, temp_l, test_size=0.50, stratify=temp_l, random_state=SEED
    )

    # ImageNet stats because the pretrained backbone expects them.
    # No rotation: it adds interpolation artifacts that can hide real deepfake cues.
    normalize = transforms.Normalize(
        mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
    )
    train_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        normalize,
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        normalize,
    ])

    def make_loader(paths, lbls, tf, shuffle):
        return DataLoader(
            DeepfakeDataset(paths, lbls, tf),
            batch_size=BATCH_SIZE,
            shuffle=shuffle,
            num_workers=NUM_WORKERS,
            persistent_workers=NUM_WORKERS > 0,
        )

    return (
        make_loader(train_p, train_l, train_tf, True),
        make_loader(val_p, val_l, eval_tf, False),
        make_loader(test_p, test_l, eval_tf, False),
    )


# ----------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------
def conv_block(in_ch, out_ch):
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


def build_model():
    if USE_PRETRAINED:
        model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        if FREEZE_BACKBONE:
            for p in model.parameters():
                p.requires_grad = False
        model.fc = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(model.fc.in_features, 2),
        )
        return model

    return nn.Sequential(
        conv_block(3, 32),
        conv_block(32, 64),
        conv_block(64, 128),
        conv_block(128, 256),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(256, 128),
        nn.ReLU(inplace=True),
        nn.Dropout(0.3),
        nn.Linear(128, 2),
    )


# ----------------------------------------------------------------------
# Train / eval helpers
# ----------------------------------------------------------------------
def run_epoch(model, loader, criterion, device, optimizer=None):
    """Runs one pass over loader. Trains if optimizer is given, else evaluates."""
    training = optimizer is not None
    model.train(training)
    total_loss, correct, total = 0.0, 0, 0

    with torch.set_grad_enabled(training):
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            if training:
                optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            if training:
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * inputs.size(0)
            correct += (outputs.argmax(dim=1) == targets).sum().item()
            total += targets.size(0)

    return total_loss / total, correct / total


def evaluate_test(model, loader, criterion, device):
    model.eval()
    test_loss, total = 0.0, 0
    all_targets, all_preds = [], []

    with torch.no_grad():
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            test_loss += criterion(outputs, targets).item() * inputs.size(0)
            total += targets.size(0)
            # Same decision rule (argmax) as training/validation
            all_preds.extend(outputs.argmax(dim=1).cpu().numpy())
            all_targets.extend(targets.cpu().numpy())

    print(f"Test loss:      {test_loss / total:.4f}")
    print(f"Test accuracy:  {accuracy_score(all_targets, all_preds):.4f}")
    print(f"Test precision: {precision_score(all_targets, all_preds, zero_division=0):.4f}")
    print(f"Test recall:    {recall_score(all_targets, all_preds, zero_division=0):.4f}")
    print(f"Test F1:        {f1_score(all_targets, all_preds, zero_division=0):.4f}")
    print("Confusion matrix (rows=true, cols=pred; 0=real, 1=fake):")
    print(confusion_matrix(all_targets, all_preds, labels=[0, 1]))


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
def main():
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    train_loader, val_loader, test_loader = build_loaders()
    print(f"Training images: {len(train_loader.dataset)} | batches: {len(train_loader)}")

    model = build_model().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(
        (p for p in model.parameters() if p.requires_grad), lr=LR, weight_decay=1e-4
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
    best_val_loss = float("inf")  # defined ONCE, before the epoch loop

    for epoch in range(1, EPOCHS + 1):
        train_loss, train_acc = run_epoch(model, train_loader, criterion, device, optimizer)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, device)
        scheduler.step()

        saved = ""
        if val_loss < best_val_loss:  # checked once per epoch
            best_val_loss = val_loss
            torch.save(model.state_dict(), CHECKPOINT_PATH)
            saved = "  <- saved best"

        print(
            f"Epoch {epoch:2d}/{EPOCHS} | "
            f"train loss {train_loss:.4f} acc {train_acc:.4f} | "
            f"val loss {val_loss:.4f} acc {val_acc:.4f}{saved}"
        )

    # test with best model
    model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=device))
    print("\nFinal evaluation on the test set (best checkpoint):")
    evaluate_test(model, test_loader, criterion, device)


if __name__ == "__main__": 
    main()