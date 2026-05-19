# import os
# import cv2
# import torch
# from ultralytics import YOLO
# from pathlib import Path


# # =========================
# # CONFIG
# # =========================

# DETECT_MODEL = "runs_yolo11/detect_elnusa_plate/weights/best.pt"

# INPUT_DIR = "coba_infer"
# OUTPUT_DIR = "cropped"

# DEVICE = 0 if torch.cuda.is_available() else "cpu"

# CONF_DETECT = 0.6
# IMG_SIZE = 512


# # =========================
# # UTILS
# # =========================

# def resize_stretch(img):
#     return cv2.resize(img, (IMG_SIZE, IMG_SIZE))


# def preprocess(img):

#     img = resize_stretch(img)

#     gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

#     return gray

# # =========================
# # MAIN
# # =========================

# def main():

#     os.makedirs(OUTPUT_DIR, exist_ok=True)

#     print("[INFO] Loading detect model...")

#     model = YOLO(DETECT_MODEL)

#     print("[INFO] Model loaded")


#     images = list(Path(INPUT_DIR).glob("*.*"))

#     print(f"[INFO] Found {len(images)} images")


#     for img_path in images:

#         print(f"\n[PROCESS] {img_path.name}")

#         raw = cv2.imread(str(img_path))

#         if raw is None:
#             continue


#         # Resize for detect
#         detect_img = resize_stretch(raw)


#         # Detect
#         result = model.predict(
#             source=detect_img,
#             imgsz=IMG_SIZE,
#             conf=CONF_DETECT,
#             device=DEVICE,
#             verbose=False
#         )[0]


#         if result.boxes is None or len(result.boxes) == 0:
#             print("⚠️ No plate")
#             continue


#         boxes = result.boxes.xyxy.cpu().numpy()


#         # Select biggest box
#         best = None
#         best_area = 0

#         for box in boxes:

#             x1, y1, x2, y2 = map(int, box)

#             area = (x2 - x1) * (y2 - y1)

#             if area > best_area:
#                 best_area = area
#                 best = (x1, y1, x2, y2)


#         if best is None:
#             continue


#         dx1, dy1, dx2, dy2 = best


#         # Crop
#         crop = detect_img[dy1:dy2, dx1:dx2]

#         if crop.size == 0:
#             continue


#         # Preprocess
#         crop_gray = preprocess(crop)


#         # Save
#         save_name = img_path.stem + ".jpg"
#         save_path = os.path.join(OUTPUT_DIR, save_name)

#         cv2.imwrite(save_path, crop_gray)

#         print("💾 Saved:", save_path)


#     print("\n🎯 Step 1 Done")


# if __name__ == "__main__":
#     main()

import os
import cv2
import torch
from ultralytics import YOLO
from pathlib import Path

# =========================
# CONFIG
# =========================

DETECT_MODEL = "runs_yolo11/detect_elnusa_plate/weights/best.pt"

INPUT_DIR = "coba_infer"
OUTPUT_DIR = "cropped"

DEVICE = 0 if torch.cuda.is_available() else "cpu"

CONF_DETECT = 0.6
IMG_SIZE = 512      # untuk YOLO inference
FINAL_SIZE = 512    # resize akhir setelah crop

# =========================
# MAIN
# =========================

def main():

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("[INFO] Loading detect model...")
    model = YOLO(DETECT_MODEL)
    print("[INFO] Model loaded")

    images = list(Path(INPUT_DIR).glob("*.*"))
    print(f"[INFO] Found {len(images)} images")

    for img_path in images:

        print(f"\n[PROCESS] {img_path.name}")

        raw = cv2.imread(str(img_path))
        if raw is None:
            continue

        h, w = raw.shape[:2]

        # 🔥 Detect langsung dari raw
        result = model.predict(
            source=raw,
            imgsz=IMG_SIZE,
            conf=CONF_DETECT,
            device=DEVICE,
            verbose=False
        )[0]

        if result.boxes is None or len(result.boxes) == 0:
            print("⚠️ No plate")
            continue

        boxes = result.boxes.xyxy.cpu().numpy()

        # Ambil bounding box terbesar
        best = None
        best_area = 0

        for box in boxes:
            x1, y1, x2, y2 = box

            x1 = max(0, int(x1))
            y1 = max(0, int(y1))
            x2 = min(w, int(x2))
            y2 = min(h, int(y2))

            area = (x2 - x1) * (y2 - y1)

            if area > best_area:
                best_area = area
                best = (x1, y1, x2, y2)

        if best is None:
            continue

        dx1, dy1, dx2, dy2 = best

        # 🔥 Crop dari RAW (full resolution)
        crop = raw[dy1:dy2, dx1:dx2]

        if crop.size == 0:
            continue

        # Grayscale
        crop_gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

        # 🔥 Resize setelah crop (kualitas tetap bagus)
        final = cv2.resize(
            crop_gray,
            (FINAL_SIZE, FINAL_SIZE),
            interpolation=cv2.INTER_CUBIC  # penting supaya tidak pecah
        )

        save_name = img_path.stem + ".jpg"
        save_path = os.path.join(OUTPUT_DIR, save_name)

        cv2.imwrite(save_path, final)

        print("💾 Saved:", save_path)

    print("\n🎯 Step 1 Done")


if __name__ == "__main__":
    main()