from ultralytics import YOLO

model = YOLO("yolo26n.pt")   # downloads automatically the first time
model.export(format="litert", imgsz=320)   # FP32, no half/quantize flag