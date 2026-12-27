import tensorflow as tf
import numpy as np
import os

# Load trained model
MODEL_PATH = "model/plant_disease_model.keras"

model = tf.keras.models.load_model(MODEL_PATH)

# Disease categories
CLASS_NAMES = [
    'Pepper__bell___Bacterial_spot',
    'Pepper__bell___healthy',
    'Potato___Early_blight',
    'Potato___Late_blight',
    'Potato___healthy',
    'Tomato_Bacterial_spot',
    'Tomato_Early_blight',
    'Tomato_Late_blight',
    'Tomato_Leaf_Mold',
    'Tomato_Septoria_leaf_spot',
    'Tomato_Spider_mites_Two_spotted_spider_mite',
    'Tomato__Target_Spot',
    'Tomato__Tomato_mosaic_virus',
    'Tomato__Tomato_YellowLeaf__Curl_Virus',
    'Tomato_healthy'
]

def predict_disease(image_path):

    image = tf.keras.utils.load_img(
        image_path,
        target_size=(128, 128)
    )

    image_array = tf.keras.utils.img_to_array(image)

    image_array = np.expand_dims(image_array, axis=0)

    predictions = model.predict(image_array)

    predicted_index = np.argmax(predictions[0])

    confidence = predictions[0][predicted_index] * 100

    disease_name = CLASS_NAMES[predicted_index]

    print("\n----- DISEASE DETECTION RESULT -----")
    print("Predicted Disease:", disease_name)
    print("Confidence:", round(float(confidence), 2), "%")


# Test image
image_path = input("Enter leaf image path: ")

if os.path.exists(image_path):
    predict_disease(image_path)
else:
    print("Image file not found!")