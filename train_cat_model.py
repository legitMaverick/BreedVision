import torch
import torch.nn as nn
import json
import os

from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from cat_model import CatBreedClassifier

EPOCHS = 15
BATCH_SIZE = 32
LR = 0.0001

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", DEVICE)

train_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.RandomResizedCrop(224),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

test_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

train_data = datasets.ImageFolder(
    "dataset/cats_split/train",
    transform=train_transform
)

val_data = datasets.ImageFolder(
    "dataset/cats_split/val",
    transform=test_transform
)

test_data = datasets.ImageFolder(
    "dataset/cats_split/test",
    transform=test_transform
)

classes = train_data.classes

assert classes == val_data.classes == test_data.classes

print("Classes:", classes)
print("Training images:", len(train_data))
print("Validation images:", len(val_data))
print("Testing images:", len(test_data))

train_loader = DataLoader(
    train_data, batch_size=BATCH_SIZE,
    shuffle=True, num_workers=0
)

val_loader = DataLoader(
    val_data, batch_size=BATCH_SIZE,
    shuffle=False, num_workers=0
)

test_loader = DataLoader(
    test_data, batch_size=BATCH_SIZE,
    shuffle=False, num_workers=0
)

model = CatBreedClassifier(
    num_classes=len(classes),
    pretrained=True
).to(DEVICE)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.AdamW(
    model.parameters(), lr=LR
)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode="max", factor=0.5, patience=2
)

os.makedirs("models", exist_ok=True)

with open("models/cat_classes.json", "w") as f:
    json.dump(classes, f, indent=4)


def evaluate(loader):
    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)
            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    return 100 * correct / total


best_accuracy = -1

for epoch in range(EPOCHS):

    model.train()

    running_loss = 0
    correct = 0
    total = 0

    for batch, (images, labels) in enumerate(train_loader):

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item() * labels.size(0)

        predictions = outputs.argmax(dim=1)

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

        if (batch + 1) % 10 == 0:
            print(
                f"Epoch {epoch + 1}/{EPOCHS} | "
                f"Batch {batch + 1}/{len(train_loader)} | "
                f"Loss: {loss.item():.4f}",
                flush=True
            )

    train_accuracy = 100 * correct / total
    val_accuracy = evaluate(val_loader)

    scheduler.step(val_accuracy)

    print(f"\nEpoch {epoch + 1}/{EPOCHS}")
    print(f"Loss: {running_loss / total:.4f}")
    print(f"Train Accuracy: {train_accuracy:.2f}%")
    print(f"Validation Accuracy: {val_accuracy:.2f}%")

    if val_accuracy > best_accuracy:

        best_accuracy = val_accuracy

        torch.save({
            "model_state_dict": model.state_dict(),
            "classes": classes,
            "accuracy": val_accuracy
        }, "models/cat_breed_best.pth")

        print("Best model saved!")

    print("-" * 50)


checkpoint = torch.load(
    "models/cat_breed_best.pth",
    map_location=DEVICE
)

model.load_state_dict(checkpoint["model_state_dict"])

test_accuracy = evaluate(test_loader)

print("\nTraining completed!")
print(f"Best Validation Accuracy: {best_accuracy:.2f}%")
print(f"Test Accuracy: {test_accuracy:.2f}%")