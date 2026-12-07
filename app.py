
import streamlit as st
from ultralytics import YOLO
from PIL import Image
import os

st.set_page_config(
    page_title="LogoVision AI",
    page_icon="🔍",
    layout="wide"
)

st.title("🔍 LogoVision")
st.subheader("AI-Powered Brand Logo Detection System")

st.write(
    "Upload an image or capture a photo to identify "
    "brand logos using artificial intelligence."
)

MODEL_PATH = import gdown

MODEL_PATH = "best.pt"

if not os.path.exists(MODEL_PATH):
    file_id = "1zAdvELO5FSWeigrSei2COWfiCDXy_OKI"

    gdown.download(
        id=file_id,
        output=MODEL_PATH,
        quiet=False
    )

@st.cache_resource
def load_model():
    return YOLO(MODEL_PATH)

if not os.path.exists(MODEL_PATH):
    st.error("AI model not found. Please add best.pt to the project.")
    st.stop()

model = load_model()

option = st.radio(
    "Choose detection method",
    ["Upload Image", "Camera Capture"],
    horizontal=True
)

uploaded_image = None

if option == "Upload Image":
    uploaded_image = st.file_uploader(
        "Choose an image",
        type=["jpg", "jpeg", "png"]
    )
else:
    uploaded_image = st.camera_input("Capture a logo")

if uploaded_image is not None:
    image = Image.open(uploaded_image).convert("RGB")

    st.image(image, caption="Original Image", use_container_width=True)

    if st.button("Detect Logos", type="primary"):
        with st.spinner("AI is detecting logos..."):
            results = model.predict(image, conf=0.25)

            result_image = results[0].plot()

            st.success("Detection completed!")

            st.image(
                result_image,
                caption="LogoVision Detection Results",
                use_container_width=True
            )

            if len(results[0].boxes) > 0:
                st.subheader("Detected Brands")

                for box in results[0].boxes:
                    class_id = int(box.cls[0])
                    confidence = float(box.conf[0])

                    brand = model.names[class_id]

                    st.write(
                        f"**{brand}** — "
                        f"Confidence: {confidence * 100:.2f}%"
                    )
            else:
                st.warning("No trained logos detected.")

st.divider()
st.caption("LogoVision | AI Mini Project | YOLO11")
              
