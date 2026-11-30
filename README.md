# Android YOLO Detection Demo

Real-time, on-device object detection on Android using **YOLO26n**, **LiteRT** (TensorFlow Lite runtime) and **CameraX**. Everything runs locally on the phone, so no internet connection or cloud service is needed.

The demo uses the pretrained COCO model (80 everyday classes such as person, car, bottle, chair, laptop and cell phone). It is meant as a quick proof of concept for running a detection model on a mid-range phone.

## Features

- Live camera preview with bounding boxes, class names and confidence scores
- Fully offline inference (the model is bundled in the app)
- On-screen FPS and timing readout (preprocessing and inference time)
- NMS-free output: YOLO26 returns final detections, so no post-processing NMS is needed

## Performance

Measured on a Samsung Galaxy A16 (8 GB, MediaTek Helio G99, CPU inference, FP32, 320x320 input):

| Metric | Value |
|---|---|
| FPS | about 10 |
| Preprocessing | about 5 ms |
| Inference | about 90 ms |

Numbers vary with device temperature, battery saver mode and thread count.

## Requirements

- Android Studio (recent version) with the Android SDK
- Android device with Android 8.0 (API 26) or higher, USB debugging or wireless debugging enabled
- Python 3.10+ with `ultralytics` (only needed to export the model)

## Project structure

```
app/src/main/
  java/com/example/detectdemo/
    MainActivity.kt    camera, preprocessing, inference, decoding
    OverlayView.kt     draws boxes and labels over the preview
  assets/
    yolo26n.tflite     exported detection model (input 320x320)
    labels.txt         80 COCO class names, one per line
mobile_export.py       exports the model to LiteRT/TFLite
mobile_inference.py    checks the exported model on a test image (desktop)
```

## Export the model

The app expects a LiteRT/TFLite export of YOLO26n at 320x320.

```bash
pip install -U ultralytics
```

```python
from ultralytics import YOLO

model = YOLO("yolo26n.pt")
model.export(format="litert", imgsz=320)   # produces yolo26n.tflite (FP32)
```

Notes:

- In recent Ultralytics versions `format="tflite"` is replaced by `format="litert"`.
- FP16 (`half=True`) is not supported by the LiteRT export. Use the default FP32, or `quantize=8` for INT8 (needs calibration data).

Copy the exported `yolo26n.tflite` and `labels.txt` into `app/src/main/assets/`.

To generate `labels.txt`:

```python
from ultralytics import YOLO

names = YOLO("yolo26n.pt").names
open("labels.txt", "w").write("\n".join(names[i] for i in range(len(names))))
```

## Model format

| | Shape | Notes |
|---|---|---|
| Input | `[1, 3, 320, 320]` float32 | channels-first (CHW), RGB, values 0 to 1 |
| Output | `[1, 300, 6]` float32 | each row is `[x1, y1, x2, y2, confidence, class_id]` in 320x320 pixel coordinates, sorted by confidence |

Other YOLO versions or export settings may produce different shapes, so the preprocessing and decoding in `MainActivity.kt` would need to be adjusted.

## Build and run

1. Open the project in Android Studio and let Gradle sync finish.
2. Connect the phone (USB debugging or wireless debugging) and select it in the device dropdown.
3. Press **Run**. Accept the camera permission on first launch.

You can also build an APK with **Build > Build APK(s)** and install it on the phone directly.

## How it works

1. CameraX delivers frames (RGBA) to an `ImageAnalysis` analyzer.
2. Each frame is rotated upright and resized to 320x320 in a single pass.
3. Pixels are converted to a CHW float tensor (RGB, 0 to 1).
4. The LiteRT `Interpreter` runs the model on the CPU.
5. Rows above the confidence threshold are converted to normalized boxes and drawn by `OverlayView`.

## Configuration

Constants at the top of `MainActivity`:

| Constant | Default | Meaning |
|---|---|---|
| `S` | 320 | model input size, must match the export |
| `CONF` | 0.35 | confidence threshold |
| `THREADS` | 4 | CPU threads for inference (try 2 or 3 on mid-range phones) |

## Troubleshooting

- **Phone not detected:** use a data-capable USB cable, set the USB mode to File transfer, and check `adb devices`. Wireless debugging or installing the APK directly also works.
- **Boxes in the wrong place:** check the input layout, RGB order and rotation handling against your own export.
- **`Didn't find op for builtin opcode` at startup:** the LiteRT runtime is older than the converter output, so try a newer `com.google.ai.edge.litert` version.
- **Low FPS:** keep battery saver off, let the phone cool down, and try a different `THREADS` value.

## Possible next steps

- INT8 quantization or the LiteRT GPU delegate for lower latency
- A custom-trained model for a specific use case
- iOS version using Core ML

## Tech stack

Kotlin, CameraX 1.4.1, LiteRT 1.4.2, Ultralytics YOLO26n, Python (export and desktop check)
