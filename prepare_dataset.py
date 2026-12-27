
import os
import random
import shutil

# Original dataset location
SOURCE_DIR = "dataset/plantvillage/PlantVillage"

# Destination folders
TRAIN_DIR = "dataset/train"
TEST_DIR = "dataset/test"

random.seed(42)

if not os.path.isdir(SOURCE_DIR):
    raise FileNotFoundError(
        f"Dataset folder not found: {SOURCE_DIR}"
    )

# Avoid accidentally duplicating previous data
for folder in [TRAIN_DIR, TEST_DIR]:
    if os.path.exists(folder) and os.listdir(folder):
        raise RuntimeError(
            f"{folder} is not empty. Check it before running."
        )

os.makedirs(TRAIN_DIR, exist_ok=True)
os.makedirs(TEST_DIR, exist_ok=True)

image_extensions = (".jpg", ".jpeg", ".png", ".bmp")

for class_name in os.listdir(SOURCE_DIR):

    class_path = os.path.join(SOURCE_DIR, class_name)

    if not os.path.isdir(class_path):
        continue

    images = [
        f for f in os.listdir(class_path)
        if f.lower().endswith(image_extensions)
        and os.path.isfile(os.path.join(class_path, f))
    ]

    random.shuffle(images)

    split_index = int(len(images) * 0.8)

    train_images = images[:split_index]
    test_images = images[split_index:]

    for folder, selected_images in [
        (TRAIN_DIR, train_images),
        (TEST_DIR, test_images)
    ]:

        output_folder = os.path.join(folder, class_name)
        os.makedirs(output_folder, exist_ok=True)

        for image_name in selected_images:
            shutil.copy2(
                os.path.join(class_path, image_name),
                os.path.join(output_folder, image_name)
            )

    print(
        f"{class_name}: "
        f"Train={len(train_images)}, "
        f"Test={len(test_images)}"
    )

print("\nDataset splitting completed!")
