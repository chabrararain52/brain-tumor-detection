import torch
import torch.nn as nn
from torchvision import transforms
from torchvision.models import resnet18
from PIL import Image

# Model define
model = resnet18()
model.fc = nn.Linear(model.fc.in_features, 2)

# trained model load
model.load_state_dict(torch.load("brain_tumor_model.pth", map_location=torch.device('cpu')))
model.eval()

# image transform
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

# image path (yahan apni image ka path do)
img_path = "test.jpg"

image = Image.open(img_path).convert("RGB")
image = transform(image)
image = image.unsqueeze(0)

# prediction
with torch.no_grad():
    output = model(image)
    _, predicted = torch.max(output, 1)

if predicted.item() == 1:
    print("Tumor Detected")
else:
    print("No Tumor")