import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models

# dataset import
from dataset_load import X_train, X_test, y_train, y_test

# Model build
model = models.Sequential()

model.add(layers.Conv2D(32, (3,3), activation='relu', input_shape=(128,128,3)))
model.add(layers.MaxPooling2D(2,2))

model.add(layers.Conv2D(64, (3,3), activation='relu'))
model.add(layers.MaxPooling2D(2,2))

model.add(layers.Conv2D(128, (3,3), activation='relu'))
model.add(layers.MaxPooling2D(2,2))

model.add(layers.Flatten())

model.add(layers.Dense(128, activation='relu'))
model.add(layers.Dense(1, activation='sigmoid'))  # binary classification

# Compile
model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# Train (IMPORTANT: use split data)
model.fit(
    X_train, y_train,
    epochs=10,
    validation_data=(X_test, y_test)
)

# Save model
model.save("brain_tumor_model.h5")

print("Model training complete!")