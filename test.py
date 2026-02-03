import torch
import torchvision.transforms as transforms
from PIL import Image
import os
from torchvision import models
import torch.nn as nn

# ===============================
# 1. LOAD CLASS NAMES
# ===============================
classes = [
    'Cashew anthracnose', 'Cashew gumosis', 'Cashew healthy', 'Cashew leaf miner', 'Cashew red rust',
    'Cassava bacterial blight', 'Cassava brown spot', 'Cassava green mite', 'Cassava healthy', 'Cassava mosaic',
    'Maize fall armyworm', 'Maize grasshoper', 'Maize healthy', 'Maize leaf beetle', 'Maize leaf blight',
    'Maize leaf spot', 'Maize streak virus',
    'Tomato healthy', 'Tomato leaf blight', 'Tomato leaf curl', 'Tomato septoria leaf spot', 'Tomato verticulium wilt'
]

# ===============================
# 2. LOAD TRAINED MODEL
# ===============================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = models.resnet50(weights=None)

# Replace final layer to match number of classes
model.fc = nn.Linear(model.fc.in_features, len(classes))

# Load saved weights
model.load_state_dict(torch.load(r"C:\Users\HP\Downloads\Florafix\resnet50_plant_disease.pth", map_location=device))
model.to(device)
model.eval()

print("Model loaded successfully!")

# ===============================
# 3. IMAGE TRANSFORMATIONS
# ===============================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# ===============================
# 4. PREDICT FUNCTION
# ===============================
def predict(image_path):
    if not os.path.exists(image_path):
        print("Error: Image not found")
        return

    img = Image.open(image_path).convert("RGB")
    img_t = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(img_t)
        _, predicted = torch.max(outputs, 1)

    predicted_class = classes[predicted.item()]
    print(f"\nPredicted Disease: **{predicted_class}**")

# ===============================
# 5. RUN TEST
# ===============================

# Change this path to your test image
test_image = r"C:\Users\HP\Downloads\Florafix\test.png"  # put your image filename here

predict(test_image)
