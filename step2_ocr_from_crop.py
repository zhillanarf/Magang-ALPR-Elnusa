import os
import cv2
import torch
from ultralytics import YOLO
from pathlib import Path


# =========================
# CONFIG
# =========================

OCR_MODEL = "runs_yolo11/elnusa_plate/weights/best.pt"

INPUT_DIR  = "cropped"
OUTPUT_DIR = "hasil_step2"

DEVICE = 0 if torch.cuda.is_available() else "cpu"

CONF_OCR = 0.35
IMG_SIZE = 512


# =========================
# CLASS ID → CHAR
# =========================

ID2CHAR = {
    0: "0", 1: "1", 2: "2", 3: "3", 4: "4",
    5: "5", 6: "6", 7: "7", 8: "8", 9: "9",
    10: "A", 11: "B", 12: "C", 13: "D", 14: "E",
    15: "F", 16: "G", 17: "H", 18: "I", 19: "J",
    20: "K", 21: "L", 22: "M", 23: "N", 24: "O",
    25: "P", 26: "Q", 27: "R", 28: "S", 29: "T",
    30: "U", 31: "V", 32: "W", 33: "X", 34: "Y",
    35: "Z"
}


# =========================
# UTILS
# =========================

def load_pred(result):
    """
    Convert YOLO OCR output → string
    """

    if result.boxes is None or len(result.boxes) == 0:
        return "", []

    chars = []
    boxes_out = []

    for box in result.boxes:

        cls = int(box.cls.item())
        xc = box.xywh[0][0].item()

        char = ID2CHAR[cls]

        chars.append((xc, char))
        boxes_out.append(box.xyxy[0].cpu().numpy())

    chars.sort(key=lambda x: x[0])

    text = "".join([c for _, c in chars])

    return text, boxes_out


# =========================
# MAIN
# =========================

def main():

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("[INFO] Loading OCR model...")

    model = YOLO(OCR_MODEL)

    print("[INFO] Model loaded")


    images = list(Path(INPUT_DIR).glob("*.*"))

    print(f"[INFO] Found {len(images)} cropped images")


    for img_path in images:

        print(f"\n[PROCESS] {img_path.name}")


        img = cv2.imread(str(img_path))

        if img is None:
            continue


        # =========================
        # OCR
        # =========================

        res = model.predict(
            source=img,
            imgsz=IMG_SIZE,
            conf=CONF_OCR,
            device=DEVICE,
            verbose=False
        )[0]


        text, boxes = load_pred(res)


        print("✅ Result:", text)


        # =========================
        # VISUALIZE
        # =========================

        vis = img.copy()


        # Draw character boxes
        for box in boxes:

            x1, y1, x2, y2 = map(int, box)

            cv2.rectangle(
                vis,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )


        # Draw plate text
        cv2.putText(
            vis,
            text,
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 255, 0),
            2
        )


        # =========================
        # SAVE
        # =========================

        save_path = os.path.join(OUTPUT_DIR, img_path.name)

        cv2.imwrite(save_path, vis)

        print("💾 Saved:", save_path)


    print("\n🎯 Step 2 Done")


# =========================
# RUN
# =========================

if __name__ == "__main__":
    main()
