import os
import torch
from ultralytics import YOLO
from collections import defaultdict

# =========================
# CONFIG
# =========================
MODEL_PATH = "runs_yolo11/elnusa_plate/weights/best.pt"
TEST_IMG_DIR = "ocr_data/test/images"
TEST_LABEL_DIR = "ocr_data/test/labels"
IMG_SIZE = 512
CONF_THRES = 0.55
DEVICE = 0 if torch.cuda.is_available() else "cpu"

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
def load_gt(label_path):
    """
    Load YOLO GT → string (sorted left to right)
    """
    chars = []
    with open(label_path, "r") as f:
        for line in f:
            cls, xc, yc, w, h = map(float, line.split())
            chars.append((xc, ID2CHAR[int(cls)]))
    chars.sort(key=lambda x: x[0])
    return "".join([c for _, c in chars])

def load_pred(result):
    """
    Load YOLO prediction → string (sorted left to right)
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
    model = YOLO(MODEL_PATH)

    total = 0
    exact_correct = 0
    char_correct = 0
    char_total = 0

    print("🔍 Testing OCR...\n")

    for img_name in os.listdir(TEST_IMG_DIR):
        if not img_name.lower().endswith((".jpg", ".png", ".jpeg")):
            continue

        img_path = os.path.join(TEST_IMG_DIR, img_name)
        label_path = os.path.join(
            TEST_LABEL_DIR,
            os.path.splitext(img_name)[0] + ".txt"
        )

        if not os.path.exists(label_path):
            continue

        # GT
        gt_text = load_gt(label_path)

        # PRED
        result = model.predict(
            source=img_path,
            imgsz=IMG_SIZE,
            conf=CONF_THRES,
            device=DEVICE,
            verbose=False
        )[0]

        pred_text = load_pred(result)

        # Exact Acc
        if pred_text == gt_text:
            exact_correct += 1

        # Char Acc
        min_len = min(len(gt_text), len(pred_text))
        for i in range(min_len):
            if gt_text[i] == pred_text[i]:
                char_correct += 1

        char_total += len(gt_text)
        total += 1

        print(f"{img_name}")
        print(f" GT  : {gt_text}")
        print(f" PR  : {pred_text}\n")

    exact_acc = exact_correct / total if total else 0
    char_acc = char_correct / char_total if char_total else 0

    print("====== RESULT ======")
    print(f"Total images : {total}")
    print(f"Exact Acc    : {exact_acc:.4f}")
    print(f"Char Acc     : {char_acc:.4f}")

if __name__ == "__main__":
    main()
