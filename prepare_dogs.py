
import os
import random
import shutil
from pathlib import Path

# Dataset paths
SOURCE_DIR = Path("dataset/dogs")
OUTPUT_DIR = Path("dataset/dogs_split")

# Split ratios
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Reproducibility
random.seed(42)

# Supported image formats
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

def prepare_dataset():

    if not SOURCE_DIR.exists():
        print("ERROR: Original dataset not found!")
        return

    breeds = [
        folder for folder in SOURCE_DIR.iterdir()
        if folder.is_dir()
    ]

    print("Total breeds found:", len(breeds))

    if len(breeds) != 120:
        print("WARNING: Expected 120 breeds.")

    # Create output directories
    for split in ["train", "val", "test"]:
        (OUTPUT_DIR / split).mkdir(
            parents=True,
            exist_ok=True
        )

    total_images = 0

    for breed_folder in sorted(breeds):

        breed = breed_folder.name

        images = [
            file for file in breed_folder.iterdir()
            if file.is_file()
            and file.suffix.lower() in IMAGE_EXTENSIONS
        ]

        random.shuffle(images)

        total = len(images)

        train_end = int(total * TRAIN_RATIO)
        val_end = train_end + int(total * VAL_RATIO)

        train_images = images[:train_end]
        val_images = images[train_end:val_end]
        test_images = images[val_end:]

        splits = {
            "train": train_images,
            "val": val_images,
            "test": test_images
        }

        for split, files in splits.items():

            destination = OUTPUT_DIR / split / breed
            destination.mkdir(
                parents=True,
                exist_ok=True
            )

            for image in files:
                shutil.copy2(
                    image,
                    destination / image.name
                )

        total_images += total

        print(
            f"{breed}: "
            f"Train={len(train_images)}, "
            f"Val={len(val_images)}, "
            f"Test={len(test_images)}"
        )

    print("\nDataset preparation completed!")
    print("Total breeds:", len(breeds))
    print("Total images:", total_images)
    print("Output directory:", OUTPUT_DIR)


if __name__ == "__main__":
    prepare_dataset()
