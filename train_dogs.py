
import os
import json
import torch
import torch.nn as nn

from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torch.optim import AdamW

from dog_model import DogBreedClassifier


# ---------------- CONFIGURATION ----------------

DATA_DIR = "dataset/dogs_split"
MODEL_DIR = "models"

BATCH_SIZE = 8
EPOCHS = 15
LEARNING_RATE = 0.0001
NUM_WORKERS = 0
PATIENCE = 5

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

os.makedirs(MODEL_DIR, exist_ok=True)

BEST_MODEL_PATH = os.path.join(
    MODEL_DIR, "dog_breed_best.pth"
)

LATEST_MODEL_PATH = os.path.join(
    MODEL_DIR, "dog_breed_latest.pth"
)

print("Device:", DEVICE, flush=True)

if DEVICE.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0), flush=True)
    torch.backends.cudnn.benchmark = True


# ---------------- IMAGE TRANSFORMS ----------------

train_transform = transforms.Compose([
    transforms.RandomResizedCrop(224),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(
        brightness=0.2,
        contrast=0.2,
        saturation=0.2
    ),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

val_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])


# ---------------- LOAD DATASETS ----------------

print("\nLoading datasets...", flush=True)

train_dataset = datasets.ImageFolder(
    os.path.join(DATA_DIR, "train"),
    transform=train_transform
)

val_dataset = datasets.ImageFolder(
    os.path.join(DATA_DIR, "val"),
    transform=val_transform
)

test_dataset = datasets.ImageFolder(
    os.path.join(DATA_DIR, "test"),
    transform=val_transform
)

class_to_idx = train_dataset.class_to_idx

if val_dataset.class_to_idx != class_to_idx:
    raise ValueError("Training and validation classes do not match!")

if test_dataset.class_to_idx != class_to_idx:
    raise ValueError("Training and test classes do not match!")

NUM_CLASSES = len(class_to_idx)

print("Number of breeds:", NUM_CLASSES, flush=True)
print("Training images:", len(train_dataset), flush=True)
print("Validation images:", len(val_dataset), flush=True)
print("Testing images:", len(test_dataset), flush=True)


# ---------------- DATA LOADERS ----------------

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS,
    pin_memory=(DEVICE.type == "cuda")
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=(DEVICE.type == "cuda")
)


# ---------------- MODEL ----------------

print("\nLoading EfficientNet-B0...", flush=True)

model = DogBreedClassifier(
    num_classes=NUM_CLASSES
).to(DEVICE)

print("Model loaded successfully!", flush=True)

criterion = nn.CrossEntropyLoss()

optimizer = AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=0.01
)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="max",
    factor=0.5,
    patience=2
)

scaler = torch.amp.GradScaler(
    "cuda",
    enabled=(DEVICE.type == "cuda")
)


# ---------------- TRAINING FUNCTION ----------------

def train_one_epoch():

    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for batch_idx, (images, labels) in enumerate(train_loader):

        images = images.to(DEVICE, non_blocking=True)
        labels = labels.to(DEVICE, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(
            device_type=DEVICE.type,
            dtype=torch.float16,
            enabled=(DEVICE.type == "cuda")
        ):

            outputs = model(images)
            loss = criterion(outputs, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item() * images.size(0)

        predictions = outputs.argmax(dim=1)

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

        if (batch_idx + 1) % 100 == 0:
            print(
                f"Training: {batch_idx + 1}/{len(train_loader)} batches",
                flush=True
            )

    epoch_loss = running_loss / total
    epoch_accuracy = 100 * correct / total

    return epoch_loss, epoch_accuracy


# ---------------- VALIDATION FUNCTION ----------------

def validate():

    model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():

        for batch_idx, (images, labels) in enumerate(val_loader):

            images = images.to(DEVICE, non_blocking=True)
            labels = labels.to(DEVICE, non_blocking=True)

            with torch.autocast(
                device_type=DEVICE.type,
                dtype=torch.float16,
                enabled=(DEVICE.type == "cuda")
            ):

                outputs = model(images)
                loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)

            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

            if (batch_idx + 1) % 20 == 0:
                print(
                    f"Validation: {batch_idx + 1}/{len(val_loader)} batches",
                    flush=True
                )

    val_loss = running_loss / total
    val_accuracy = 100 * correct / total

    return val_loss, val_accuracy


# ---------------- MAIN TRAINING LOOP ----------------

best_accuracy = 0.0
best_epoch = 0
epochs_without_improvement = 0

print("\nStarting training...\n", flush=True)

for epoch in range(EPOCHS):

    print(
        f"\nStarting epoch {epoch + 1}/{EPOCHS}",
        flush=True
    )

    train_loss, train_accuracy = train_one_epoch()

    print("\nTraining completed. Starting validation...", flush=True)

    val_loss, val_accuracy = validate()

    scheduler.step(val_accuracy)

    print(f"\nEpoch [{epoch + 1}/{EPOCHS}]", flush=True)

    print(
        f"Train Loss: {train_loss:.4f} | "
        f"Train Accuracy: {train_accuracy:.2f}%",
        flush=True
    )

    print(
        f"Val Loss: {val_loss:.4f} | "
        f"Val Accuracy: {val_accuracy:.2f}%",
        flush=True
    )

    # Save latest checkpoint after every completed epoch
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "class_to_idx": class_to_idx,
        "epoch": epoch + 1,
        "val_accuracy": val_accuracy,
        "best_accuracy": best_accuracy
    }

    torch.save(checkpoint, LATEST_MODEL_PATH)

    # Save best model
    if val_accuracy > best_accuracy:

        best_accuracy = val_accuracy
        best_epoch = epoch + 1
        epochs_without_improvement = 0

        checkpoint["best_accuracy"] = best_accuracy

        torch.save(checkpoint, BEST_MODEL_PATH)

        print("Best model saved!", flush=True)

    else:

        epochs_without_improvement += 1

    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()

    if epochs_without_improvement >= PATIENCE:

        print("\nEarly stopping triggered.", flush=True)
        break


# ---------------- SAVE CLASS LABELS ----------------

with open(
    os.path.join(MODEL_DIR, "dog_classes.json"),
    "w"
) as f:

    json.dump(class_to_idx, f, indent=4)


print("\nTraining completed!", flush=True)
print("Best epoch:", best_epoch, flush=True)

print(
    f"Best validation accuracy: {best_accuracy:.2f}%",
    flush=True
)

print("Best model:", BEST_MODEL_PATH, flush=True)
print("Latest model:", LATEST_MODEL_PATH, flush=True)
