import random
import shutil
from pathlib import Path

random.seed(42)

source = Path("data/cats/images")
destination = Path("dataset/cats_split")

breeds = [
    "Abyssinian",
    "Bengal",
    "Birman",
    "Bombay",
    "British_Shorthair",
    "Egyptian_Mau",
    "Maine_Coon",
    "Persian",
    "Ragdoll",
    "Russian_Blue",
    "Siamese",
    "Sphynx"
]

for breed in breeds:
    images = sorted(source.glob(f"{breed}_*.jpg"))
    random.shuffle(images)

    n = len(images)
    train_end = int(n * 0.70)
    val_end = int(n * 0.85)

    splits = {
        "train": images[:train_end],
        "val": images[train_end:val_end],
        "test": images[val_end:]
    }

    for split, files in splits.items():
        folder = destination / split / breed
        folder.mkdir(parents=True, exist_ok=True)

        for image in files:
            shutil.copy2(image, folder / image.name)

    print(
        f"{breed}: "
        f"Train={len(splits['train'])}, "
        f"Val={len(splits['val'])}, "
        f"Test={len(splits['test'])}"
    )

print("Cat dataset preparation completed!")