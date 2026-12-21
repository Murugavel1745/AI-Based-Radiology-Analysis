```python
from pathlib import Path

import streamlit as st
import numpy as np
import joblib

from PIL import Image
from skimage.feature import hog


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Radiology AI Dashboard",
    page_icon="🫁",
    layout="wide"
)

ROOT = Path(__file__).resolve().parent


# ==========================================
# 2. LOAD CSS
# ==========================================

def load_css(file_name):
    css_path = ROOT / file_name

    if css_path.exists():
        st.markdown(
            f"<style>{css_path.read_text(encoding='utf-8')}</style>",
            unsafe_allow_html=True
        )


load_css("style.css")


# ==========================================
# 3. LOAD TRAINED MODELS
# ==========================================

@st.cache_resource
def load_models():

    model_files = {
        "SVM": "svm_model.pkl",
        "Logistic Regression": "logistic_model.pkl",
        "Random Forest": "random_forest_model.pkl"
    }

    models = {}

    for model_name, filename in model_files.items():

        model_path = ROOT / filename

        if not model_path.exists():
            raise FileNotFoundError(
                f"Missing model file: {filename}"
            )

        models[model_name] = joblib.load(model_path)

    return models


try:
    models = load_models()

except Exception as error:
    st.error("Unable to load trained models.")
    st.exception(error)
    st.stop()


# ==========================================
# 4. DASHBOARD HEADER
# ==========================================

st.title("🫁 AI-Based Radiology Analysis")

st.write(
    "Educational Machine Learning Prototype "
    "for Chest X-ray Image Classification"
)

st.divider()


# ==========================================
# 5. SIDEBAR
# ==========================================

st.sidebar.title("Project Information")

st.sidebar.write("Dataset: Chest X-Ray Images")
st.sidebar.write("Classes: NORMAL / PNEUMONIA")
st.sidebar.write("Feature Extraction: HOG")

selected_model = st.sidebar.selectbox(
    "Select Machine Learning Model",
    list(models.keys())
)


# ==========================================
# 6. MODEL PERFORMANCE
# ==========================================

st.subheader("Model Performance Comparison")

col1, col2, col3 = st.columns(3)

col1.metric("SVM Accuracy", "76.76%")
col2.metric("Logistic Regression", "75.64%")
col3.metric("Random Forest", "72.92%")

st.divider()


# ==========================================
# 7. IMAGE UPLOAD
# ==========================================

st.subheader("Upload Chest X-ray Image")

uploaded_file = st.file_uploader(
    "Choose an X-ray image",
    type=["jpg", "jpeg", "png"]
)


# ==========================================
# 8. IMAGE PROCESSING
# ==========================================

if uploaded_file is not None:

    try:

        # Open image using Pillow
        original_image = Image.open(uploaded_file).convert("RGB")

        # Display uploaded image
        col1, col2 = st.columns(2)

        with col1:
            st.image(
                original_image,
                caption="Uploaded Chest X-ray",
                use_container_width=True
            )

        # Convert image to grayscale
        grayscale_image = original_image.convert("L")

        # Resize image
        resized_image = grayscale_image.resize(
            (128, 128),
            Image.Resampling.LANCZOS
        )

        # Convert image into NumPy array
        image_array = np.array(
            resized_image,
            dtype=np.uint8
        )

        # ==================================
        # 9. HOG FEATURE EXTRACTION
        # ==================================

        features = hog(
            image_array,
            orientations=9,
            pixels_per_cell=(16, 16),
            cells_per_block=(2, 2),
            block_norm="L2-Hys"
        )

        features = features.reshape(1, -1)

        st.success("Image uploaded and processed successfully!")

        # ==================================
        # 10. MODEL PREDICTION
        # ==================================

        if st.button("Analyze X-ray Image", type="primary"):

            model = models[selected_model]

            # Check feature compatibility
            expected_features = getattr(
                model,
                "n_features_in_",
                None
            )

            if (
                expected_features is not None
                and features.shape[1] != expected_features
            ):
                st.error(
                    f"Feature mismatch! Model expects "
                    f"{expected_features} features, but "
                    f"received {features.shape[1]}."
                )

                st.stop()

            # Generate prediction
            prediction = model.predict(features)[0]

            # Handle numeric or text labels
            if isinstance(prediction, (int, np.integer)):
                label_mapping = {
                    0: "NORMAL",
                    1: "PNEUMONIA"
                }

                result = label_mapping.get(
                    int(prediction),
                    str(prediction)
                )

            else:
                result = str(prediction).strip().upper()

            # Display result
            st.subheader("Experimental Model Output")

            if result == "NORMAL":

                st.success("Model Output: NORMAL")

            elif result == "PNEUMONIA":

                st.warning("Model Output: PNEUMONIA")

            else:

                st.info(f"Model Output: {result}")

            st.write("Selected Model:", selected_model)

            st.caption(
                "This is an educational model prediction, "
                "not a medical diagnosis. Do not use it "
                "for clinical decisions."
            )

    except Exception as error:

        st.error("An error occurred during image processing or prediction.")

        st.exception(error)


# ==========================================
# 11. FOOTER
# ==========================================

st.divider()

st.caption(
    "AI-Based Radiology and Medical Imaging Analysis | "
    "Educational Project"
)
```
