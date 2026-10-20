from ultralytics import YOLO

# Load a model
model = YOLO("yolo26n-seg.yaml")  # build a new model from YAML

# Train the model
results = model.train(data="coco8-seg.yaml", epochs=100, imgsz=640)
