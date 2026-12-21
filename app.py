
import streamlit as st
import numpy as np
import joblib

from skimage.feature import hog
from PIL import Image
from pathlib import Path


# --------------------------------
# PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="Radiology AI Dashboard",
    page_icon="🫁",
    layout="wide"
)


# --------------------------------
# LOAD CSS
# --------------------------------

def load_css(file_name):
    css_path = Path(__file__).parent / file_name

    if css_path.exists():
        st.markdown(
            f"<style>{css_path.read_text()}</style>",
            unsafe_allow_html=True
        )

load_css("style.css")


# --------------------------------
# LOAD TRAINED MODELS
# --------------------------------

@st.cache_resource
def load_models():
    model_dir = Path(__file__).parent

    models = {
        "SVM": joblib.load(model_dir / "svm_model.pkl"),
        "Logistic Regression": joblib.load(
            model_dir / "logistic_model.pkl"
        ),
        "Random Forest": joblib.load(
            model_dir / "random_forest_model.pkl"
        )
    }

    return models


models = load_models()


# --------------------------------
# DASHBOARD TITLE
# --------------------------------

st.title("🫁 AI-Based Radiology Analysis")

st.write(
    "Educational Machine Learning Prototype "
    "for Chest X-ray Image Classification"
)

st.divider()


# --------------------------------
# SIDEBAR
# --------------------------------

st.sidebar.title("Project Information")

st.sidebar.write("Dataset: Chest X-Ray Images")
st.sidebar.write("Classes: NORMAL / PNEUMONIA")
st.sidebar.write("Feature Extraction: HOG")

selected_model = st.sidebar.selectbox(
    "Select Machine Learning Model",
    ["SVM", "Logistic Regression", "Random Forest"]
)


# --------------------------------
# MODEL COMPARISON
# --------------------------------

st.subheader("Model Performance Comparison")

col1, col2, col3 = st.columns(3)

col1.metric("SVM Accuracy", "76.76%")
col2.metric("Logistic Regression", "75.64%")
col3.metric("Random Forest", "72.92%")

st.divider()


# --------------------------------
# IMAGE UPLOAD
# --------------------------------

st.subheader("Upload Chest X-ray Image")

uploaded_file = st.file_uploader(
    "Choose an X-ray image",
    type=["jpg", "jpeg", "png"]
)


if uploaded_file is not None:

    try:
        # Read image using Pillow (no OpenCV required)
        original_image = Image.open(uploaded_file)

        # Display uploaded image
        col1, col2 = st.columns(2)

        with col1:
            st.image(
                original_image,
                caption="Uploaded Chest X-ray",
                use_container_width=True
            )

        # --------------------------------
        # IMAGE PREPROCESSING
        # --------------------------------

        grayscale_image = original_image.convert("L")

        resized_image = grayscale_image.resize(
            (128, 128),
            Image.Resampling.LANCZOS
        )

        image_array = np.array(resized_image)

        # --------------------------------
        # HOG FEATURE EXTRACTION
        # --------------------------------

        features = hog(
            image_array,
            orientations=9,
            pixels_per_cell=(16, 16),
            cells_per_block=(2, 2)
        )

        features = features.reshape(1, -1)

        # --------------------------------
        # MODEL PREDICTION
        # --------------------------------

        if st.button("Analyze X-ray Image"):

            model = models[selected_model]

            prediction = model.predict(features)[0]

            label_mapping = {
                0: "NORMAL",
                1: "PNEUMONIA"
            }

            result = label_mapping[int(prediction)]

            st.subheader("Experimental Model Output")

            if result == "NORMAL":
                st.success("Model Output: NORMAL")
            else:
                st.warning("Model Output: PNEUMONIA")

            st.write("Selected Model:", selected_model)

            st.caption(
                "This is an educational model prediction, "
                "not a medical diagnosis. Do not use it "
                "for clinical decisions."
            )

    except Exception as error:
        st.error(f"Image processing error: {error}")


# --------------------------------
# FOOTER
# --------------------------------

st.divider()

st.caption(
    "AI-Based Radiology and Medical Imaging Analysis | "
    "Educational Project"
)
