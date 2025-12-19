import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image

# Load model
model = tf.keras.models.load_model("eye_disease_model.h5")

# Class labels (adjust according to dataset)
class_names = ['Cataract', 'Glaucoma', 'Normal']

# Load image
img = image.load_img("sample_eye.jpg", target_size=(224, 224))
img_array = image.img_to_array(img)
img_array = img_array / 255.0
img_array = np.expand_dims(img_array, axis=0)

# Prediction
prediction = model.predict(img_array)
predicted_class = class_names[np.argmax(prediction)]

print(" Detected Eye Condition:", predicted_class)
