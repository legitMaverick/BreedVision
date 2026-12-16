import os
import zipfile
import torch

folder = os.path.join(
    "breedvision_model.pth",
    "breedvision_model"
)

print("Checking checkpoint folder:", folder)

# Check whether this folder is already a ZIP archive
print("Is ZIP file:", zipfile.is_zipfile(folder))

# Check the internal files
for root, dirs, files in os.walk(folder):
    for name in files:
        path = os.path.join(root, name)
        print(path, os.path.getsize(path), "bytes")