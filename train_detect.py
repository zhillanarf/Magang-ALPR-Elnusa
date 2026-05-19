from ultralytics import YOLO
import torch

def main():
    # =========================
    # CONFIG
    # =========================
    DATA_YAML = "detect_data/data.yaml"
    MODEL = "yolo11n.pt"
    EPOCHS = 100
    IMG_SIZE = 512
    BATCH = 16
    DEVICE = 0 if torch.cuda.is_available() else "cpu"

    # =========================
    # LOAD MODEL
    # =========================
    model = YOLO(MODEL)

    # =========================
    # TRAIN
    # =========================
    model.train(
        data=DATA_YAML,
        epochs=EPOCHS,
        imgsz=IMG_SIZE,
        batch=BATCH,
        device=DEVICE,
        workers=8,
        optimizer="AdamW",
        lr0=1e-3,
        patience=30,
        project="runs_yolo11",
        name="detect_elnusa_plate",
        exist_ok=True
    )

    print("✅ Training selesai")

if __name__ == "__main__":
    main()
