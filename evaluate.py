import numpy as np
import tensorflow as tf
from dataset_load import X_test, y_test

# model load karo
model = tf.keras.models.load_model("brain_tumor_model.h5")

# evaluation
loss, accuracy = model.evaluate(X_test, y_test)

print("Test Loss:", loss)
print("Test Accuracy:", accuracy)