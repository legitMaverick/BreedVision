
from datasets import load_dataset
from PIL import Image
import os
import io

print("Downloading Stanford Dogs dataset...")

dataset = load_dataset("RMASD/stanford-dogs")

output_dir = "dataset/dogs"
os.makedirs(output_dir, exist_ok=True)

for split in dataset:
    print("Processing:", split)

    for i, item in enumerate(dataset[split]):

        breed = item["class_name"]

        breed_dir = os.path.join(output_dir, breed)
        os.makedirs(breed_dir, exist_ok=True)

        image_data = item["image"]

        try:
            if isinstance(image_data, dict):
                if image_data.get("bytes") is not None:
                    image = Image.open(
                        io.BytesIO(image_data["bytes"])
                    ).convert("RGB")

                elif image_data.get("path") is not None:
                    image = Image.open(
                        image_data["path"]
                    ).convert("RGB")

                else:
                    print("Skipping image:", i)
                    continue
            else:
                image = image_data.convert("RGB")

            image.save(
                os.path.join(
                    breed_dir,
                    f"{split}_{i}.jpg"
                )
            )

        except Exception as e:
            print(f"Skipping image {i}: {e}")

    print("Completed:", split)

print("Dataset extraction completed!")
