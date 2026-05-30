# ==========================================
# YOLOv8 CPU Optimized Fire/Smoke Training
# ==========================================

from ultralytics import YOLO
import torch


def main():

    # =========================
    # Device
    # =========================
    device = 'cpu'
    print(f"\nUsing device: {device}")

    # =========================
    # Load YOLOv8 Nano Model
    # =========================
    model = YOLO("yolov8n.pt")

    # =========================
    # Train Model
    # =========================
    results = model.train(

        # Dataset Path
        data=r"C:\Users\singh\OneDrive\Desktop\FirenSmoke\fire-and-smoke-detection-1\data.yaml",

        # =========================
        # Training Settings
        # =========================
        epochs=200,
        patience=15,

        batch=4,
        imgsz=416,

        device=device,
        workers=0,

        # =========================
        # Optimizer
        # =========================
        optimizer='SGD',

        lr0=0.005,
        lrf=0.01,

        momentum=0.9,
        weight_decay=0.0005,

        # =========================
        # CPU Optimization
        # =========================
        freeze=10,
        cache=False,

        # =========================
        # Augmentations
        # =========================
        hsv_h=0.015,
        hsv_s=0.5,
        hsv_v=0.4,

        degrees=5.0,
        translate=0.05,
        scale=0.3,
        shear=1.0,

        fliplr=0.5,
        mosaic=0.3,

        # =========================
        # Validation & Saving
        # =========================
        val=True,
        plots=True,

        save=True,
        save_period=10,

        # =========================
        # Output Folder
        # =========================
        project='runs/fire_smoke_detection',
        name='cpu_optimized_v3',

        exist_ok=True
    )

    print("\n✅ Training Complete!")
    print("📊 Results saved in:")
    print("runs/fire_smoke_detection/cpu_optimized_v3/")


if __name__ == "__main__":
    main()