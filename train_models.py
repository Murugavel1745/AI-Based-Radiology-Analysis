
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# Load datasets
train_data = np.load("processed_data/train_features.npz")
test_data = np.load("processed_data/test_features.npz")

# Separate features and labels
X_train = train_data["features"]
y_train = train_data["labels"]

X_test = test_data["features"]
y_test = test_data["labels"]

# Create Random Forest model
rf_model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight="balanced",
    n_jobs=-1
)

# Train model
print("Training Random Forest...")
rf_model.fit(X_train, y_train)

# Make predictions
y_pred = rf_model.predict(X_test)

# Evaluate model
accuracy = accuracy_score(y_test, y_pred)

print("\nRandom Forest Results")
print("---------------------")
print("Accuracy:", accuracy * 100, "%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nActual label values:", np.unique(y_test))
