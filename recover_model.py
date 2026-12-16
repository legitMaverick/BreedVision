import os
import zipfile
import torch

source = os.path.join("breedvision_model.pth", "breedvision_model")
output = "breedvision_model_recovered.pth"

if not os.path.isdir(source):
    print("ERROR: Checkpoint folder not found:", source)
    exit()

print("Rebuilding model checkpoint...")

with zipfile.ZipFile(output, "w", zipfile.ZIP_STORED) as archive:
    for root, dirs, files in os.walk(source):
        for name in files:
            path = os.path.join(root, name)
            relative_path = os.path.relpath(path, source)
            archive_name = os.path.join("breedvision_model", relative_path)
            archive.write(path, archive_name)

print("Archive created:", output)
print("Testing checkpoint...")

try:
    checkpoint = torch.load(
        output,
        map_location="cpu",
        weights_only=True
    )
    print("SUCCESS! Checkpoint loaded.")
    print("Checkpoint type:", type(checkpoint))

    if isinstance(checkpoint, dict):
        print("Checkpoint keys:", list(checkpoint.keys())[:20])

except Exception as e:
    print("Checkpoint loading failed:")
    print(type(e).__name__, str(e))