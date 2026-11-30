# from ultralytics import YOLO

# # a) visual check on a test image (save instead of show, in case there's no display)
# m = YOLO("yolo26n.tflite")
# r = m("image.jpg", imgsz=320, conf=0.25)
# r[0].save("check.jpg")
# print("detections:", [(r[0].names[int(c)], round(float(s), 2)) for c, s in zip(r[0].boxes.cls, r[0].boxes.conf)])

# # b) shapes
# try:
#     from ai_edge_litert.interpreter import Interpreter
# except ImportError:
#     from tensorflow.lite import Interpreter   # fallback

# i = Interpreter(model_path="yolo26n.tflite")
# i.allocate_tensors()
# inp = i.get_input_details()[0]
# print("IN :", inp["shape"], inp["dtype"])
# for o in i.get_output_details():
#     print("OUT:", o["shape"], o["dtype"])

# # c) labels
# names = YOLO("yolo26n.pt").names
# open("labels.txt", "w").write("\n".join(names[k] for k in range(len(names))))
# print("labels.txt written:", len(names), "classes")

import numpy as np, cv2
from ai_edge_litert.interpreter import Interpreter

i = Interpreter(model_path="yolo26n.tflite")
i.allocate_tensors()
inp, out = i.get_input_details()[0], i.get_output_details()[0]

img = cv2.imread("image.jpg")
h, w = img.shape[:2]
x = cv2.cvtColor(cv2.resize(img, (320, 320)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
x = np.transpose(x, (2, 0, 1))[None]          # HWC -> CHW, add batch

i.set_tensor(inp["index"], x)
i.invoke()
y = i.get_tensor(out["index"])[0]             # (300, 6)

print("image size:", w, h)
print(y[:8].round(3))                         # first rows
print("max coord:", y[:, :4].max().round(2))