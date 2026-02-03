import os
import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, random_split
from sklearn.model_selection import train_test_split
from torchvision.datasets import ImageFolder
from torch.optim import Adam
import matplotlib.pyplot as plt
from PIL import Image, UnidentifiedImageError

class SafeImageFolder(datasets.ImageFolder):
    def __getitem__(self, index):
        path, target = self.samples[index]
        try:
            sample = self.loader(path)
        except (UnidentifiedImageError, OSError):
            print(f"Corrupted image skipped: {path}")
            return self.__getitem__((index + 1) % len(self.samples))
        if self.transform is not None:
            sample = self.transform(sample)
        return sample, target


# --------------------------------------------------------
# 1. DEVICE (GPU if available)
# --------------------------------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# --------------------------------------------------------
# 2. DATA PATH
# --------------------------------------------------------
DATA_DIR = "data"    # update if your folder name is different

# --------------------------------------------------------
# 3. TRANSFORMS (Preprocessing + Augmentation)
# --------------------------------------------------------
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(20),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],   # Imagenet mean
                         [0.229, 0.224, 0.225])   # Imagenet std
])

val_test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# --------------------------------------------------------
# 4. LOAD DATASET
# --------------------------------------------------------
dataset = SafeImageFolder(DATA_DIR, transform=train_transform)
class_names = dataset.classes
num_classes = len(class_names)
print("Classes:", class_names)
print("Total Images:", len(dataset))

# --------------------------------------------------------
# 5. TRAIN / VAL / TEST SPLIT
# --------------------------------------------------------
train_size = int(0.7 * len(dataset))
val_size = int(0.15 * len(dataset))
test_size = len(dataset) - train_size - val_size

train_ds, val_ds, test_ds = random_split(dataset, [train_size, val_size, test_size])

# Apply validation transform to val + test sets
val_ds.dataset.transform = val_test_transform
test_ds.dataset.transform = val_test_transform

# --------------------------------------------------------
# 6. DATALOADERS
# --------------------------------------------------------
BATCH_SIZE = 32

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)
test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

# --------------------------------------------------------
# 7. LOAD PRETRAINED RESNET50
# --------------------------------------------------------
model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)

# Freeze earlier layers
for param in model.parameters():
    param.requires_grad = False

# Replace final layer (fc) with our classifier
model.fc = nn.Linear(model.fc.in_features, num_classes)

model = model.to(device)

# --------------------------------------------------------
# 8. LOSS & OPTIMIZER
# --------------------------------------------------------
criterion = nn.CrossEntropyLoss()
optimizer = Adam(model.fc.parameters(), lr=0.001)

# --------------------------------------------------------
# 9. TRAINING LOOP
# --------------------------------------------------------
EPOCHS = 10
train_losses, val_losses = [], []

for epoch in range(EPOCHS):
    model.train()
    total_train_loss = 0

    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)

        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_train_loss += loss.item()

    # Validation
    model.eval()
    total_val_loss = 0

    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)
            total_val_loss += loss.item()

    avg_train = total_train_loss / len(train_loader)
    avg_val = total_val_loss / len(val_loader)

    train_losses.append(avg_train)
    val_losses.append(avg_val)

    print(f"Epoch {epoch+1}/{EPOCHS} | Train Loss: {avg_train:.4f} | Val Loss: {avg_val:.4f}")

# --------------------------------------------------------
# 10. SAVE MODEL
# --------------------------------------------------------
torch.save(model.state_dict(), "resnet50_plant_disease.pth")
print("Model saved as resnet50_plant_disease.pth")

# --------------------------------------------------------
# 11. PLOT LOSS CURVE
# --------------------------------------------------------
plt.plot(train_losses, label="Train Loss")
plt.plot(val_losses, label="Val Loss")
plt.legend()
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training & Validation Loss")
plt.show()

# --------------------------------------------------------
# 12. TEST ACCURACY
# --------------------------------------------------------
correct = 0
total = 0

model.eval()
with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        _, preds = torch.max(outputs, 1)

        total += labels.size(0)
        correct += (preds == labels).sum().item()

test_acc = 100 * correct / total
print("Test Accuracy:", test_acc, "%")
