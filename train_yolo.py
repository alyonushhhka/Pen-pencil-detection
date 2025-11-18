from ultralytics import YOLO
import torch

# Проверяем доступность MPS для Mac M2
device = 'mps' if torch.backends.mps.is_available() else 'cpu'
print(f"Using device: {device}")

# Загружаем модель
model = YOLO('yolov8s.pt')

# Обучаем модель с оптимизированными параметрами
results = model.train(
    data='data.yaml',
    epochs=100,        # Уменьшим до 100 эпох
    imgsz=640,
    batch=8,
    device=device,
    patience=15,
    name='yolov8n_pen_pencil',
    plots=True,
    save=True
)