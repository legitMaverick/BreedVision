
import os
import json
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import seaborn as sns

from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from dog_model import DogBreedClassifier


# ---------------- CONFIGURATION ----------------

DATA_DIR = "dataset/dogs_split"
MODEL_PATH = "models/dog_breed_best.pth"
CLASS_PATH = "models/dog_classes.json"

BATCH_SIZE = 8

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", DEVICE)

if DEVICE.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))


# ---------------- TRANSFORMS ----------------

test_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])


# ---------------- LOAD TEST DATASET ----------------

print("\nLoading test dataset...")

test_dataset = datasets.ImageFolder(
    os.path.join(DATA_DIR, "test"),
    transform=test_transform
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=(DEVICE.type == "cuda")
)

print("Test images:", len(test_dataset))
print("Number of classes:", len(test_dataset.classes))


# ---------------- LOAD CLASS LABELS ----------------

with open(CLASS_PATH, "r") as f:
    saved_class_to_idx = json.load(f)

# JSON keys are strings, so convert indices to integers.
saved_class_to_idx = {
    name: int(index)
    for name, index in saved_class_to_idx.items()
}

if saved_class_to_idx != test_dataset.class_to_idx:
    raise ValueError("Test dataset class mapping does not match!")

idx_to_class = {
    index: name
    for name, index in saved_class_to_idx.items()
}

class_names = [
    idx_to_class[i]
    for i in range(len(idx_to_class))
]


# ---------------- LOAD TRAINED MODEL ----------------

print("\nLoading best trained model...")

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=True
)

model = DogBreedClassifier(
    num_classes=len(class_names)
).to(DEVICE)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()

print("Best checkpoint epoch:", checkpoint["epoch"])
print(
    "Best validation accuracy:",
    f'{checkpoint["val_accuracy"]:.2f}%'
)


# ---------------- EVALUATION ----------------

print("\nStarting test evaluation...\n")

all_predictions = []
all_labels = []

with torch.no_grad():

    for batch_idx, (images, labels) in enumerate(test_loader):

        images = images.to(DEVICE, non_blocking=True)

        with torch.autocast(
            device_type=DEVICE.type,
            dtype=torch.float16,
            enabled=(DEVICE.type == "cuda")
        ):

            outputs = model(images)

        predictions = outputs.argmax(dim=1)

        all_predictions.extend(
            predictions.cpu().tolist()
        )

        all_labels.extend(
            labels.tolist()
        )

        if (batch_idx + 1) % 20 == 0:
            print(
                f"Evaluated {batch_idx + 1}/{len(test_loader)} batches",
                flush=True
            )


# ---------------- METRICS ----------------

accuracy = accuracy_score(
    all_labels,
    all_predictions
)

print("\n========== TEST RESULTS ==========")

print("Total test images:", len(all_labels))

print(f"Test Accuracy: {accuracy * 100:.2f}%")


print("\n========== CLASSIFICATION REPORT ==========")

print(
    classification_report(
        all_labels,
        all_predictions,
        labels=list(range(len(class_names))),
        target_names=class_names,
        zero_division=0
    )
)


# ---------------- CONFUSION MATRIX ----------------

cm = confusion_matrix(
    all_labels,
    all_predictions,
    labels=list(range(len(class_names)))
)

plt.figure(figsize=(24, 20))

sns.heatmap(
    cm,
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names
)

plt.title("Dog Breed Classification Confusion Matrix")
plt.xlabel("Predicted Breed")
plt.ylabel("Actual Breed")

plt.xticks(rotation=90, fontsize=5)
plt.yticks(rotation=0, fontsize=5)

plt.tight_layout()

plt.savefig(
    "models/dog_confusion_matrix.png",
    dpi=200
)

plt.close()

print("\nConfusion matrix saved!")


# ---------------- MOST CONFUSED BREEDS ----------------

print("\n========== MOST CONFUSED BREEDS ==========")

for i, breed in enumerate(class_names):

    row = cm[i].copy()

    # Ignore correct predictions
    row[i] = 0

    if row.sum() == 0:
        continue

    confused_index = row.argmax()

    print(
        f"{breed} confused with "
        f"{class_names[confused_index]}: "
        f"{row[confused_index]} images"
    )


# ---------------- SAVE RESULTS ----------------

with open(
    "models/dog_test_results.json",
    "w"
) as f:

    json.dump(
        {
            "test_accuracy": accuracy * 100,
            "total_test_images": len(all_labels),
            "best_checkpoint_epoch": checkpoint["epoch"],
            "validation_accuracy": checkpoint["val_accuracy"]
        },
        f,
        indent=4
    )

print("\nEvaluation completed successfully!")
print("Results saved in models/")
