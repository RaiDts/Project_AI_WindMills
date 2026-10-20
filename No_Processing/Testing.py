import cv2
import ultralytics import YOLO

model = YOLO("yolo26n.pt") # Picks and downloads the model

image = cv2.imread("car.png")
results = model(image) # runs modle on the image
result = results[0]

# What does the model think it is
for box in result.boxes:
    x1, y1, x2, y2 = box.xyxy[0].tolist() # makes box with corners
    name = result.names[int(box.cls)] # class name
    conf = float(box.conf) # how sure is it (confidence)
    print(name, round(conf,2), int(x1), int(y1), int(x2), int (y2))

# Draw the boxes and show the image
annotated = result.plot()
cv2.imshow("YOLO", annotated)
cv2.waitkey(0)
cv2.destroyAllWindows()