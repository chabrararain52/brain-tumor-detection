import numpy as np
import tensorflow as tf
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns
import matplotlib.pyplot as plt

# load dataset
from dataset_load import X_test, y_test

# load model
model = tf.keras.models.load_model("brain_tumor_model.h5")

# predictions (probability → 0/1)
y_pred = model.predict(X_test)
y_pred = (y_pred > 0.5).astype(int)

# confusion matrix
cm = confusion_matrix(y_test, y_pred)

print("Confusion Matrix:\n", cm)

# classification report
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# visualization
plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt="d")
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()