import os
import cv2
import torch
from ultralytics import YOLO
from pathlib import Path


# =========================
# CONFIG
# =========================

DETECT_MODEL = "runs_yolo11/detect_elnusa_plate/weights/best.pt"

INPUT_DIR  = "detect_data/test/images"
OUTPUT_DIR = "cropped"

DEVICE = 0 if torch.cuda.is_available() else "cpu"

CONF_DETECT = 0.6
IMG_SIZE = 512


# =========================
# UTILS
# =========================

def resize_stretch(img):
    return cv2.resize(img, (IMG_SIZE, IMG_SIZE))


def preprocess_crop(img):
    """
    Grayscale + resize 512
    """
    img = resize_stretch(img)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    return gray


# =========================
# MAIN
# =========================

def main():

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("[INFO] Loading model...")

    detect_model = YOLO(DETECT_MODEL)

    print("[INFO] Model loaded")

    image_list = list(Path(INPUT_DIR).glob("*.*"))

    print(f"[INFO] Found {len(image_list)} images")


    for img_path in image_list:

        print(f"\n[PROCESS] {img_path.name}")

        raw = cv2.imread(str(img_path))

        if raw is None:
            print("⚠️ Failed read image")
            continue


        # =========================
        # Resize for detect
        # =========================

        detect_img = resize_stretch(raw)


        # =========================
        # Detect
        # =========================

        det = detect_model.predict(
            source=detect_img,
            imgsz=IMG_SIZE,
            conf=CONF_DETECT,
            device=DEVICE,
            verbose=False
        )[0]


        if det.boxes is None or len(det.boxes) == 0:
            print("⚠️ No plate detected")
            continue


        boxes = det.boxes.xyxy.cpu().numpy()


        # =========================
        # Select biggest box
        # =========================

        best = None
        best_area = 0

        for box in boxes:

            x1, y1, x2, y2 = map(int, box)

            area = (x2 - x1) * (y2 - y1)

            if area > best_area:
                best_area = area
                best = (x1, y1, x2, y2)


        if best is None:
            print("⚠️ No valid box")
            continue


        dx1, dy1, dx2, dy2 = best


        # =========================
        # Crop
        # =========================

        crop = detect_img[dy1:dy2, dx1:dx2]

        if crop.size == 0:
            print("⚠️ Empty crop")
            continue


        # =========================
        # Preprocess
        # =========================

        crop_gray = preprocess_crop(crop)


        # =========================
        # Save
        # =========================

        save_name = img_path.stem + "_crop.jpg"
        save_path = os.path.join(OUTPUT_DIR, save_name)

        cv2.imwrite(save_path, crop_gray)

        print("💾 Saved:", save_path)


    print("\n🎯 Done")


# =========================
# RUN
# =========================

if __name__ == "__main__":
    main()
