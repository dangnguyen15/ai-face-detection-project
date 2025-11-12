import os
from ultralytics import YOLO

def generate_labels(image_folder, label_folder, model):
    os.makedirs(label_folder, exist_ok=True)

    for filename in os.listdir(image_folder):
        if filename.lower().endswith((".jpg", ".jpeg", ".png")):
            img_path = os.path.join(image_folder, filename)
            results = model(img_path, verbose=False)[0]

            label_path = os.path.join(label_folder, os.path.splitext(filename)[0] + ".txt")
            with open(label_path, "w") as f:
                if results.boxes is not None and len(results.boxes) > 0:
                    for box in results.boxes:
                        cls = int(box.cls[0])
                        x, y, w, h = box.xywhn[0]
                        f.write(f"{cls} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n")
                else:
                    # Tạo file rỗng nếu không phát hiện được gì
                    f.write("")

            print(f"Đã tạo label: {label_path}")

if __name__ == "__main__":
    model = YOLO("yolov8n.pt")  # hoặc model fine-tune cho face detection nếu có

    # Tạo label cho ảnh train
    generate_labels("dataset/images/train", "dataset/labels/train", model)

    # Tạo label cho ảnh val
    generate_labels("dataset/images/val", "dataset/labels/val", model)

