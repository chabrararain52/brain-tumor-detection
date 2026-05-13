from sklearn.model_selection import train_test_split

import os
import cv2
import numpy as np

images = []
labels = []

dataset_path = "dataset"   # apna folder name check karo

categories = ["yes", "no"]  # tumor / no tumor

for label in categories:
    folder_path = os.path.join(dataset_path, label)
    
    for img_name in os.listdir(folder_path):
        img_path = os.path.join(folder_path, img_name)
        
        img = cv2.imread(img_path)
        
        if img is not None:
            img = cv2.resize(img, (128, 128))
            images.append(img)
            labels.append(categories.index(label))

print("Images loaded:", len(images))
print("Labels loaded:", len(labels))

# Convert to numpy arrays
images = np.array(images, dtype="float32")
labels = np.array(labels)

# Normalize (0-255 → 0-1)
images = images / 255.0

# Check final shape
print("Images shape:", images.shape)
print("Labels shape:", labels.shape)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    images, labels, test_size=0.2, random_state=42
)

print("Train data:", X_train.shape)
print("Test data:", X_test.shape)