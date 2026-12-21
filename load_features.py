
import numpy as np

# Load datasets
train_data = np.load("processed_data/train_features.npz")
test_data = np.load("processed_data/test_features.npz")
val_data = np.load("processed_data/val_features.npz")

# Display array names
print("Training files:", train_data.files)
print("Testing files:", test_data.files)
print("Validation files:", val_data.files)

# Display shapes of training arrays
for key in train_data.files:
    print(key, train_data[key].shape)

# Display shapes of testing arrays
for key in test_data.files:
    print(key, test_data[key].shape)

# Display shapes of validation arrays
for key in val_data.files:
    print(key, val_data[key].shape)

print("\n--- TRAINING DATA DETAILS ---")

for key in train_data.files:
    print(f"{key}: Shape = {train_data[key].shape}")

print("\n--- TESTING DATA DETAILS ---")

for key in test_data.files:
    print(f"{key}: Shape = {test_data[key].shape}")

print("\n--- VALIDATION DATA DETAILS ---")

for key in val_data.files:
    print(f"{key}: Shape = {val_data[key].shape}")