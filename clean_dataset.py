import os
from PIL import Image, UnidentifiedImageError

dataset_dir = r"C:\Users\HP\Downloads\Florafix\data"

bad_files = []

print("\nScanning dataset for corrupted images...\n")

for root, dirs, files in os.walk(dataset_dir):
    for file in files:
        path = os.path.join(root, file)

        # Only check common image formats
        if not file.lower().endswith((".jpg", ".jpeg", ".png")):
            continue

        try:
            img = Image.open(path)
            img.verify()  # verifies file integrity
        except (UnidentifiedImageError, OSError, IOError):
            bad_files.append(path)

print(f"\nFound {len(bad_files)} corrupted images.\n")

for file in bad_files:
    print("Deleting:", file)
    os.remove(file)

print("\nCleaning complete! All corrupted images removed.\n")
