import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import cv2
import os
from ultralytics import YOLO
import threading
import mediapipe as mp
import numpy as np
import math

# Load YOLO model
try:
    model = YOLO("runs/detect/face_detector/weights/best.pt")
    model.conf = 0.5
except Exception as e:
    messagebox.showerror("Model Error", f"Could not load YOLO model: {str(e)}")
    exit()

# MediaPipe face mesh
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(static_image_mode=False, max_num_faces=5, min_detection_confidence=0.5)

# Landmark indexes
EYES_IDX = list(range(33, 133)) + list(range(362, 383))
NOSE_IDX = [1, 2, 3, 4, 5, 94, 97, 98, 168]
MOUTH_IDX = list(range(78, 88)) + list(range(308, 318))

# Utility functions
def euclidean(p1, p2):
    return math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)

def detect_expression(face_landmarks, image_shape):
    h, w = image_shape[:2]
    def get_point(idx):
        lm = face_landmarks.landmark[idx]
        return int(lm.x * w), int(lm.y * h)
    mouth_h = euclidean(get_point(13), get_point(14))
    mouth_w = euclidean(get_point(61), get_point(291))
    eye_h = euclidean(get_point(159), get_point(145))
    mouth_ratio = mouth_w / (mouth_h + 1e-6)
    if mouth_ratio > 2.5 and mouth_w > 60:
        return "Smile"
    elif mouth_h > 25 and eye_h < 8:
        return "Cry"
    else:
        return "Neutral"

def detect_face_with_landmarks(image):
    results = model(image, verbose=False)[0]
    boxes = results.boxes
    faces = []
    for box in boxes:
        conf = box.conf[0].item()
        if conf < model.conf:
            continue
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        faces.append((x1, y1, x2, y2, conf))
    return faces

def extract_region(source_img, face_landmarks, indexes):
    h, w = source_img.shape[:2]
    points = []
    for idx in indexes:
        if idx >= len(face_landmarks.landmark):
            continue
        lm = face_landmarks.landmark[idx]
        x = int(lm.x * w)
        y = int(lm.y * h)
        points.append((x, y))
    if not points:
        return None
    x_coords, y_coords = zip(*points)
    x_min, x_max = max(min(x_coords) - 5, 0), min(max(x_coords) + 5, w)
    y_min, y_max = max(min(y_coords) - 5, 0), min(max(y_coords) + 5, h)
    return source_img[y_min:y_max, x_min:x_max]

def draw_landmarks(image, original):
    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb_image)
    regions = {"eye": None, "nose": None, "mouth": None}
    expression = "Unknown"

    # Draw face boxes
    faces = detect_face_with_landmarks(image)
    for (x1, y1, x2, y2, conf) in faces:
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(image, f"{conf:.2f}", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 255, 255), 2)

    # Draw landmarks
    if results.multi_face_landmarks:
        h, w = image.shape[:2]
        for face_landmarks in results.multi_face_landmarks:
            for lm in face_landmarks.landmark:
                x = int(lm.x * w)
                y = int(lm.y * h)
                cv2.circle(image, (x, y), 1, (0, 0, 255), -1)
            expression = detect_expression(face_landmarks, image.shape)
            regions["eye"] = extract_region(original, face_landmarks, EYES_IDX)
            regions["nose"] = extract_region(original, face_landmarks, NOSE_IDX)
            regions["mouth"] = extract_region(original, face_landmarks, MOUTH_IDX)
            break
    return image, regions, expression

def display_region(region, label):
    if region is not None and region.size != 0:
        img_rgb = cv2.cvtColor(region, cv2.COLOR_BGR2RGB)
        img_pil = Image.fromarray(img_rgb)
        img_resized = img_pil.resize((100, 100), Image.LANCZOS)
        img_tk = ImageTk.PhotoImage(img_resized)
        label.config(image=img_tk)
        label.image = img_tk
    else:
        label.config(image="", text="")

def open_image(label_image, label_status, label_eye, label_nose, label_mouth):
    file_path = filedialog.askopenfilename(filetypes=[("Image Files", "*.jpg;*.jpeg;*.png")])
    if file_path:
        try:
            image = cv2.imread(file_path)
            original = image.copy()
            image, regions, expression = draw_landmarks(image, original)
            faces = detect_face_with_landmarks(image)

            img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            img_pil = Image.fromarray(img_rgb)
            ratio = min(600 / img_pil.width, 500 / img_pil.height)
            resized = img_pil.resize((int(img_pil.width * ratio), int(img_pil.height * ratio)), Image.LANCZOS)
            img_tk = ImageTk.PhotoImage(resized)

            label_image.config(image=img_tk)
            label_image.image = img_tk

            display_region(regions["eye"], label_eye)
            display_region(regions["nose"], label_nose)
            display_region(regions["mouth"], label_mouth)

            if not faces:
                label_status.config(text="❌ No face detected")
            else:
                confidences = [f"{conf:.2f}" for (_, _, _, _, conf) in faces]
                label_status.config(text=f"✔ Expression: {expression} | Faces: {len(faces)} | Conf: {', '.join(confidences)}")


        except Exception as e:
            messagebox.showerror("Detection Error", str(e))

def run_webcam(label_status, label_eye, label_nose, label_mouth):
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        messagebox.showerror("Webcam Error", "Could not access webcam")
        return
    label_status.config(text="📷 Press 'Q' to quit webcam window")

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        original = frame.copy()
        frame, regions, expression = draw_landmarks(frame, original)
        faces = detect_face_with_landmarks(frame)

        display_region(regions["eye"], label_eye)
        display_region(regions["nose"], label_nose)
        display_region(regions["mouth"], label_mouth)

        cv2.putText(frame, f"{expression} | Faces: {len(faces)}", (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (50, 255, 50), 2)

        cv2.imshow("Live", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    label_status.config(text="✅ Webcam closed")

def main():
    window = tk.Tk()
    window.title("Face Detection")
    window.geometry("800x880")
    window.configure(bg='#e6f2ff')

    title = tk.Label(window, text="Face Detection",
                     font=("Segoe UI", 18, "bold"), bg='#e6f2ff')
    title.pack(pady=15)

    image_frame = tk.Frame(window, bg="white", relief="solid", bd=1)
    image_frame.pack(pady=10, padx=20, expand=True, fill=tk.BOTH)

    label_image = tk.Label(image_frame, bg="white")
    label_image.pack(expand=True)

    label_status = tk.Label(window, text="Upload an image or run webcam", font=("Segoe UI", 12), bg='#e6f2ff')
    label_status.pack(pady=5)

    btn_frame = tk.Frame(window, bg='#e6f2ff')
    btn_frame.pack(pady=5)

    region_frame = tk.Frame(window, bg='#e6f2ff')
    region_frame.pack(pady=10)

    label_eye = tk.Label(region_frame, text="Eye", font=("Segoe UI", 10), bg='white', width=100, height=100)
    label_eye.grid(row=0, column=0, padx=10)

    label_nose = tk.Label(region_frame, text="Nose", font=("Segoe UI", 10), bg='white', width=100, height=100)
    label_nose.grid(row=0, column=1, padx=10)

    label_mouth = tk.Label(region_frame, text="Mouth", font=("Segoe UI", 10), bg='white', width=100, height=100)
    label_mouth.grid(row=0, column=2, padx=10)

    upload_btn = tk.Button(btn_frame, text="Upload Image", font=("Segoe UI", 12), bg="#0a3d62", fg="white",
                           command=lambda: open_image(label_image, label_status, label_eye, label_nose, label_mouth))
    upload_btn.grid(row=0, column=0, padx=10)

    webcam_btn = tk.Button(btn_frame, text="Start Webcam", font=("Segoe UI", 12), bg="#009432", fg="white",
                           command=lambda: threading.Thread(target=run_webcam,
                                                            args=(label_status, label_eye, label_nose, label_mouth),
                                                            daemon=True).start())
    webcam_btn.grid(row=0, column=1, padx=10)

    window.mainloop()

if __name__ == "__main__":
    main()

