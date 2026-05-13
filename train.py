import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from torchvision.models import resnet18
import os

# Image Transform
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

# Dataset Load
dataset = datasets.ImageFolder("dataset", transform=transform)

# DataLoader
loader = DataLoader(dataset, batch_size=8, shuffle=True)

# Model
model = resnet18(pretrained=True)

# Output Layer Change
model.fc = nn.Linear(model.fc.in_features, 2)

# Loss and Optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Training
epochs = 5

for epoch in range(epochs):
    running_loss = 0.0

    for images, labels in loader:

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

    print(f"Epoch {epoch+1}, Loss: {running_loss}")

# Save Model
torch.save(model.state_dict(), "brain_tumor_model.pth")

print("Model Training Complete!")