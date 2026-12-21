import streamlit as st
import numpy as np
import cv2
import joblib

from skimage.feature import hog
from PIL import Image
from io import BytesIO

from pathlib import Path
import streamlit as st

def load_css(file_name: str):
    css = Path(__file__).parent / file_name
    st.markdown(f"<style>{css.read_text()}</style>", unsafe_allow_html=True)

load_css("style.css")


st.set_page_config(
    page_title="Radiology AI Dashboard",
    page_icon="🫁",
    layout="wide"
)

# --------------------------------
# LOAD TRAINED MODELS
# --------------------------------

@st.cache_resource
def load_models():
    models = {
        "SVM": joblib.load("svm_model.pkl"),
        "Logistic Regression": joblib.load("logistic_model.pkl"),
        "Random Forest": joblib.load("random_forest_model.pkl")
    }
    return models

models = load_models()

# --------------------------------
# DASHBOARD TITLE
# --------------------------------

st.title(" 🫁  AI-Based Radiology Analysis")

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

# ---------------------------------
# MODEL COMPARISON
# ---------------------------------

st.subheader("Model Performance Comparison")

col1, col2, col3 = st.columns(3)

col1.metric("SVM Accuracy", "76.76%")
col2.metric("Logistic Regression", "75.64%")
col3.metric("Random Forest", "72.92%")

st.markdown('<div style="height: 16px;"></div>', unsafe_allow_html=True)
st.divider()
st.markdown('<div style="height: 16px;"></div>', unsafe_allow_html=True)

# ---------------------------------
# IMAGE UPLOAD
# ---------------------------------

st.subheader("Upload Chest X-ray Image")

uploaded_file = st.file_uploader(
    "Choose an X-ray image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image_bytes = np.frombuffer(
        uploaded_file.getvalue(),
        np.uint8
    )

    image = cv2.imdecode(
        image_bytes,
        cv2.IMREAD_GRAYSCALE
    )

    if image is None:
        st.error("Unable to read the uploaded image.")

    else:

        col1, col2 = st.columns(2)

        with col1:
            st.image(
                Image.open(BytesIO(uploaded_file.getvalue())),
                caption="Uploaded Chest X-ray",
                use_container_width=True
            )

        # --------------------------------
        # IMAGE PREPROCESSING
        # --------------------------------

        resized_image = cv2.resize(
            image,
            (128, 128)
        )

        # --------------------------------
        # HOG FEATURE EXTRACTION
        # --------------------------------

        features = hog(
            resized_image,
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

# --------------------------------
# FOOTER
# --------------------------------

st.divider()

st.caption(
    "AI-Based Radiology and Medical Imaging Analysis | "
    "Educational Project"
)
