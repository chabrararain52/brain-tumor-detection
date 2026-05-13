import tensorflow as tf

print("Loading model...")

model = tf.keras.models.load_model("brain_tumor_model.h5")

print("MODEL LOADED SUCCESSFULLY")