import gradio as gr
import numpy as np
import cv2
import joblib
from skimage.feature import hog
import time

MODELS_DIR = "models"

clf = joblib.load(f"{MODELS_DIR}/svm_model.joblib")
scaler = joblib.load(f"{MODELS_DIR}/scaler.joblib")
hog_params = joblib.load(f"{MODELS_DIR}/hog_params.joblib")

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

LABEL_MAP = {0: "angry", 3: "happy", 4: "sad", 6: "neutral"}


def predict(image):
    start_time = time.time()

    if image is None:
        return None, None, None, {}, "No image provided"

    img_gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    faces = face_cascade.detectMultiScale(img_gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))

    if len(faces) == 0:
        return image, None, None, {}, "No face detected. Try a clearer, front-facing photo."

    # pick the largest detected face
    faces = sorted(faces, key=lambda f: f[2] * f[3], reverse=True)
    x, y, w, h = faces[0]

    annotated = image.copy()
    cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 255, 0), 2)

    face_crop = img_gray[y:y + h, x:x + w]
    face_resized = cv2.resize(face_crop, (48, 48))

    face_normalized = face_resized.astype(np.float32) / 255.0
    features = hog(face_normalized, **hog_params).reshape(1, -1)
    features_scaled = scaler.transform(features)

    probs = clf.predict_proba(features_scaled)[0]
    class_order = clf.classes_
    confidence_dict = {LABEL_MAP[c]: float(p) for c, p in zip(class_order, probs)}

    elapsed_ms = (time.time() - start_time) * 1000
    timing_msg = f"Processed in {elapsed_ms:.0f} ms"

    return annotated, face_crop, face_resized, confidence_dict, timing_msg


demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="numpy", label="Upload a face photo", sources=["upload", "webcam"]),
    outputs=[
        gr.Image(label="Face Detected (bounding box)"),
        gr.Image(label="Cropped Face"),
        gr.Image(label="Processed 48x48 Input"),
        gr.Label(label="Predicted Expression", num_top_classes=4),
        gr.Textbox(label="Processing Time"),
    ],
    title="Facial Expression Recognition (HOG + SVM)",
    description=(
        "Upload a near-frontal face photo. The model detects the face, processes it to "
        "48x48 grayscale, and classifies the *visible expression* shown in the face - "
        "not the person's actual emotional state - as angry, happy, sad, or neutral. "
        "Works best with a single, clear, well-lit, front-facing face."
    ),
    examples=[
        "demo_images/sample1.png",
        "demo_images/sample2.png",
        "demo_images/sample3.png",
        "demo_images/sample4.png",
        "demo_images/sample5.png",
    ],
)

if __name__ == "__main__":
    demo.launch()
