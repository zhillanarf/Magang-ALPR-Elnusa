import os
import cv2
import torch
from ultralytics import YOLO
from pathlib import Path


# =========================
# CONFIG
# =========================

DETECT_MODEL = "runs_yolo11/detect_elnusa_plate/weights/best.pt"
OCR_MODEL    = "runs_yolo11/elnusa_plate/weights/best.pt"

INPUT_DIR  = "detect_data/test/images"
OUTPUT_DIR = "results_infer"

DEVICE = 0 if torch.cuda.is_available() else "cpu"

CONF_DETECT = 0.6
CONF_OCR    = 0.55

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

def resize_stretch(img):
    return cv2.resize(img, (IMG_SIZE, IMG_SIZE))


def preprocess_ocr(img):

    img = resize_stretch(img)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    gray = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    return gray


def load_pred_ocr(result):
    """
    COPY dari test_ocr
    """

    if result.boxes is None:
        return ""

    chars = []

    for box in result.boxes:

        cls = int(box.cls.item())
        xc = box.xywh[0][0].item()

        chars.append((xc, ID2CHAR[cls]))

    chars.sort(key=lambda x: x[0])

    return "".join([c for _, c in chars])


# =========================
# MAIN
# =========================

def main():

    os.makedirs(OUTPUT_DIR, exist_ok=True)


    print("[INFO] Loading models...")

    detect_model = YOLO(DETECT_MODEL)
    ocr_model    = YOLO(OCR_MODEL)

    print("[INFO] Models loaded")


    image_list = list(Path(INPUT_DIR).glob("*.*"))

    print(f"[INFO] Found {len(image_list)} images")


    for img_path in image_list:

        print(f"\n[PROCESS] {img_path.name}")

        raw = cv2.imread(str(img_path))

        if raw is None:
            continue


        # =========================
        # DETECT PREP
        # =========================
        detect_img = resize_stretch(raw)

        h, w = raw.shape[:2]


        # =========================
        # DETECT
        # =========================
        det = detect_model.predict(
            source=detect_img,
            imgsz=IMG_SIZE,
            conf=CONF_DETECT,
            device=DEVICE,
            verbose=False
        )[0]


        if det.boxes is None:
            print("⚠️ No plate")
            continue


        boxes = det.boxes.xyxy.cpu().numpy()


        best = None
        best_area = 0


        for box in boxes:

            x1, y1, x2, y2 = map(int, box)

            area = (x2 - x1) * (y2 - y1)

            if area > best_area:
                best_area = area
                best = (x1, y1, x2, y2)


        dx1, dy1, dx2, dy2 = best


        # =========================
        # CROP
        # =========================
        crop = detect_img[dy1:dy2, dx1:dx2]


        # =========================
        # OCR PREP
        # =========================
        ocr_img = preprocess_ocr(crop)


        # =========================
        # OCR
        # =========================
        ocr_res = ocr_model.predict(
            source=ocr_img,
            imgsz=IMG_SIZE,
            conf=CONF_OCR,
            device=DEVICE,
            verbose=False
        )[0]


        plate_text = load_pred_ocr(ocr_res)


        print("✅ Result:", plate_text)


        # =========================
        # VIS
        # =========================

        sx = w / IMG_SIZE
        sy = h / IMG_SIZE

        rx1 = int(dx1 * sx)
        ry1 = int(dy1 * sy)
        rx2 = int(dx2 * sx)
        ry2 = int(dy2 * sy)


        vis = raw.copy()

        cv2.rectangle(
            vis,
            (rx1, ry1),
            (rx2, ry2),
            (0,255,0),
            2
        )

        cv2.putText(
            vis,
            plate_text,
            (rx1, max(ry1-10, 25)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0,255,0),
            2
        )


        save_path = os.path.join(OUTPUT_DIR, img_path.name)

        cv2.imwrite(save_path, vis)

        print("💾 Saved:", save_path)


    print("\n🎯 Done")


# =========================
# RUN
# =========================

if __name__ == "__main__":
    main()
