
import os
import cv2
import numpy as np
from skimage.feature import hog

# Dataset path
dataset_path = "chest_xray/chest_xray"

folders = ["train", "test", "val"]
categories = ["NORMAL", "PNEUMONIA"]

# Create output folder
os.makedirs("processed_data", exist_ok=True)

for folder in folders:

    features = []
    labels = []

    print("\nProcessing:", folder)

    for category in categories:

        path = os.path.join(dataset_path, folder, category)

        label = 0 if category == "NORMAL" else 1

        for filename in os.listdir(path):

            if not filename.lower().endswith((".jpg", ".jpeg", ".png")):
                continue

            image_path = os.path.join(path, filename)

            image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

            if image is None:
                continue

            image = cv2.resize(image, (128, 128))

            feature = hog(
                image,
                orientations=9,
                pixels_per_cell=(16, 16),
                cells_per_block=(2, 2)
            )

            features.append(feature)
            labels.append(label)

    features = np.array(features, dtype=np.float32)
    labels = np.array(labels)

    # Save extracted features
    np.savez_compressed(
        f"processed_data/{folder}_features.npz",
        features=features,
        labels=labels
    )

    print("Images processed:", len(labels))
    print("Feature shape:", features.shape)
    print("Saved successfully!")
    
print("\nHOG extraction completed!")
