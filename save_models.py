
import numpy as np
import joblib

from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

# Load training data
train_data = np.load("processed_data/train_features.npz")

X_train = train_data["features"]
y_train = train_data["labels"]

# Train SVM
print("Training SVM...")
svm_model = SVC(kernel="linear", random_state=42)
svm_model.fit(X_train, y_train)

# Train Logistic Regression
print("Training Logistic Regression...")
lr_model = LogisticRegression(max_iter=1000, random_state=42)
lr_model.fit(X_train, y_train)

# Train Random Forest
print("Training Random Forest...")
rf_model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight="balanced",
    n_jobs=-1
)
rf_model.fit(X_train, y_train)

# Save models
joblib.dump(svm_model, "svm_model.pkl")
joblib.dump(lr_model, "logistic_model.pkl")
joblib.dump(rf_model, "random_forest_model.pkl")

print("\nAll models saved successfully!")
