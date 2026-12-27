import tensorflow as tf
from tensorflow.keras import layers, models
import os

# Dataset paths
TRAIN_DIR = "dataset/train"
TEST_DIR = "dataset/test"

# Image settings
IMG_SIZE = (128, 128)
BATCH_SIZE = 32

print("Loading dataset...")

class_names = [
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

# Load training data
train_data = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    image_size=IMG_SIZE,
    class_names=class_names,
    batch_size=BATCH_SIZE,
    label_mode="categorical",
    validation_split=0.2,
    subset="training",
    seed=42
)

# Load validation data
val_data = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    image_size=IMG_SIZE,
    class_names=class_names,
    batch_size=BATCH_SIZE,
    label_mode="categorical",
    validation_split=0.2,
    subset="validation",
    seed=42
)

# Load test data
test_data = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR,
    image_size=IMG_SIZE,
    class_names=class_names,
    batch_size=BATCH_SIZE,
    label_mode="categorical"
)

# Class names

num_classes = len(class_names)

print("Detected classes:", class_names)
print("Total classes:", num_classes)

# Optimize dataset loading
AUTOTUNE = tf.data.AUTOTUNE
train_data = train_data.prefetch(buffer_size=AUTOTUNE)
val_data = val_data.prefetch(buffer_size=AUTOTUNE)
test_data = test_data.prefetch(buffer_size=AUTOTUNE)

# CNN Model
model = models.Sequential([
    layers.Input(shape=(128, 128, 3)),
    layers.Rescaling(1./255),

    layers.Conv2D(32, (3, 3), activation="relu"),
    layers.MaxPooling2D(2, 2),

    layers.Conv2D(64, (3, 3), activation="relu"),
    layers.MaxPooling2D(2, 2),

    layers.Conv2D(128, (3, 3), activation="relu"),
    layers.MaxPooling2D(2, 2),

    layers.Flatten(),
    layers.Dense(128, activation="relu"),
    layers.Dropout(0.3),
    layers.Dense(num_classes, activation="softmax")
])

# Compile model
model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

print("\nModel Summary:")
model.summary()

# Training
print("\nStarting model training...")

history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=10
)

# Evaluate model
print("\nEvaluating model...")

test_loss, test_accuracy = model.evaluate(test_data)

print("Test Accuracy:", round(test_accuracy * 100, 2), "%")

# Save model
os.makedirs("model", exist_ok=True)

model.save("model/plant_disease_model.keras")

print("\nModel saved successfully!")
print("Training completed!")