
from pathlib import Path
import random

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from torchvision import transforms

from transformers import (
    ViTImageProcessor,
    ViTForImageClassification,
    TrainingArguments,
    Trainer,
)

# --------------------------------------------------
# Settings
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "DeepFakeDetection"

MODEL_NAME = "google/vit-base-patch16-224-in21k"
OUTPUT_DIR = "./vit_deepfake"

N_PER_CLASS = 4000
SEED = 42
NUM_WORKERS = 0

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

print("Using device:", "cuda" if torch.cuda.is_available() else "cpu")

# --------------------------------------------------
# Load image paths
# --------------------------------------------------

def list_images(folder):
    if not folder.is_dir():
        raise FileNotFoundError(f"Missing folder: {folder}")

    return sorted(
        str(p) for p in folder.rglob("*")
        if p.is_file() and p.suffix.lower() in EXTENSIONS
    )


real_images = list_images(DATA_PATH / "real")
fake_images = list_images(DATA_PATH / "fake")

rng = random.Random(SEED)

real_images = rng.sample(
    real_images, min(N_PER_CLASS, len(real_images))
)
fake_images = rng.sample(
    fake_images, min(N_PER_CLASS, len(fake_images))
)

image_paths = real_images + fake_images
labels = [0] * len(real_images) + [1] * len(fake_images)

print(
    f"Total: {len(image_paths)} | "
    f"Real: {len(real_images)} | "
    f"Fake: {len(fake_images)}"
)

# --------------------------------------------------
# Train / validation / test split (80/10/10)
# --------------------------------------------------

train_p, temp_p, train_l, temp_l = train_test_split(
    image_paths,
    labels,
    test_size=0.20,
    stratify=labels,
    random_state=SEED,
)

val_p, test_p, val_l, test_l = train_test_split(
    temp_p,
    temp_l,
    test_size=0.50,
    stratify=temp_l,
    random_state=SEED,
)

print(f"Training images: {len(train_p)}")
print(f"Validation images: {len(val_p)}")
print(f"Testing images: {len(test_p)}")

# --------------------------------------------------
# Image processor and transformations
# --------------------------------------------------

processor = ViTImageProcessor.from_pretrained(MODEL_NAME)

image_mean = processor.image_mean
image_std = processor.image_std

# ViT-B/16 pretrained checkpoint expects 224x224
IMAGE_SIZE = 224

train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=image_mean,
        std=image_std,
    ),
])

eval_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=image_mean,
        std=image_std,
    ),
])

# --------------------------------------------------
# Custom PyTorch Dataset
# --------------------------------------------------

class DeepfakeDataset(Dataset):

    def __init__(self, image_paths, labels, transform):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, index):
        image = Image.open(
            self.image_paths[index]
        ).convert("RGB")

        pixel_values = self.transform(image)

        return {
            "pixel_values": pixel_values,
            "labels": torch.tensor(
                self.labels[index],
                dtype=torch.long,
            ),
        }


train_dataset = DeepfakeDataset(
    train_p, train_l, train_transform
)

val_dataset = DeepfakeDataset(
    val_p, val_l, eval_transform
)

test_dataset = DeepfakeDataset(
    test_p, test_l, eval_transform
)

# --------------------------------------------------
# Model
# --------------------------------------------------

id2label = {
    0: "Real",
    1: "Fake",
}

label2id = {
    "Real": 0,
    "Fake": 1,
}

model = ViTForImageClassification.from_pretrained(
    MODEL_NAME,
    num_labels=2,
    id2label=id2label,
    label2id=label2id,
)

# --------------------------------------------------
# Evaluation metrics
# --------------------------------------------------

def compute_metrics(eval_pred):
    logits = eval_pred.predictions

    if isinstance(logits, tuple):
        logits = logits[0]

    predictions = np.argmax(logits, axis=-1)
    labels = eval_pred.label_ids

    precision, recall, f1, _ = precision_recall_fscore_support(
        labels,
        predictions,
        average="binary",
        pos_label=1,
        zero_division=0,
    )

    accuracy = accuracy_score(labels, predictions)

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }

# --------------------------------------------------
# Training arguments
# --------------------------------------------------

args = TrainingArguments(
    output_dir=OUTPUT_DIR,

    eval_strategy="epoch",
    save_strategy="epoch",

    learning_rate=2e-5,

    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,

    num_train_epochs=3,

    weight_decay=0.02,

    load_best_model_at_end=True,
    metric_for_best_model="f1",
    greater_is_better=True,

    save_total_limit=2,
    logging_steps=50,

    dataloader_num_workers=NUM_WORKERS,

    remove_unused_columns=False,

    report_to="none",
    seed=SEED,
)

# --------------------------------------------------
# Trainer
# --------------------------------------------------

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    compute_metrics=compute_metrics,
)

trainer.train()

test_results = trainer.evaluate(
    eval_dataset=test_dataset,
    metric_key_prefix="test",
)

print("\nFinal Test Results")

for metric, value in test_results.items():
    print(f"{metric}: {value}")

# --------------------------------------------------
# Save model
# --------------------------------------------------

trainer.save_model("./vit_deepfake_best")
processor.save_pretrained("./vit_deepfake_best")

print("Model saved successfully.")
