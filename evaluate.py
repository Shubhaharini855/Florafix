import torch
import torch.nn as nn
from torchvision import models, transforms
from torch.utils.data import DataLoader
from PIL import Image, ImageFile, UnidentifiedImageError
from tqdm import tqdm
import os

ImageFile.LOAD_TRUNCATED_IMAGES = True

# ======================================
# CUSTOM DATASET THAT SKIPS BAD IMAGES
# ======================================
from torchvision.datasets import ImageFolder

class SafeImageFolder(ImageFolder):
    def __getitem__(self, index):
        try:
            return super().__getitem__(index)
        except (UnidentifiedImageError, OSError):
            # Skip corrupted image
            return None

# ======================================
# LOAD MODEL
# ======================================
num_classes = 22
model_path = r"C:\Users\HP\Downloads\Florafix\resnet50_plant_disease.pth"
test_dir = r"C:\Users\HP\Downloads\Florafix\data"# change if needed

print("Rebuilding model...")
model = models.resnet50(weights=None)
model.fc = nn.Linear(model.fc.in_features, num_classes)

print("Loading weights...")
state_dict = torch.load(model_path, map_location="cpu")
model.load_state_dict(state_dict)
model.eval()

# ======================================
# TRANSFORMS
# ======================================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

# ======================================
# LOAD DATASET
# ======================================
print("Loading dataset...")
dataset = SafeImageFolder(test_dir, transform=transform)

# Remove None entries caused by corrupted files
dataset.samples = [
    (path, class_idx)
    for path, class_idx in dataset.samples
    if os.path.isfile(path)
]

loader = DataLoader(dataset, batch_size=32, shuffle=False)

print(f"Valid images found: {len(dataset)}")

# ======================================
# EVALUATION
# ======================================
correct = 0
total = 0

print("\nEvaluating...\n")

for batch in tqdm(loader, desc="Processing", unit="batch"):
    if batch is None:
        continue

    images, labels = batch
    outputs = model(images)
    _, predicted = torch.max(outputs, 1)

    total += labels.size(0)
    correct += (predicted == labels).sum().item()

accuracy = (correct / total) * 100

print("\n======================================")
print(f"FINAL MODEL ACCURACY: {accuracy:.2f}%")
print("======================================")
