import os
import cv2
from ultralytics import YOLO

# find the files next to this script, no matter which folder VS Code runs it from
scriptFolder = os.path.dirname(os.path.abspath(__file__))

model = YOLO(os.path.join(scriptFolder, "yolo26n-seg.pt"))   # downloads into this folder the first time

image = cv2.imread(os.path.join(scriptFolder, "bus.jpg"))
if image is None:
    raise FileNotFoundError("Could not find bus.jpg next to testing.py")

result = model(image)[0]   # one result per image

# what did it find?
for box in result.boxes:
    x1, y1, x2, y2 = box.xyxy[0].tolist()     # corners of the box in pixels
    name = result.names[int(box.cls)]         # class name, e.g. "person"
    conf = float(box.conf)                    # how sure the model is, 0 to 1
    print(name, round(conf, 2), int(x1), int(y1), int(x2), int(y2))

# show the image with the boxes drawn on it
cv2.imshow("YOLO", result.plot())
cv2.waitKey(0)
cv2.destroyAllWindows()