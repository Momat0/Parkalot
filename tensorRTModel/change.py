from ultralytics import YOLO
# Load the YOLO26 model
model = YOLO("models/char.pt")

# Export the model to TensorRT format
model.export(format="engine",half = True, imgsz=480) 

# Load the exported TensorRT model
tensorrt_model = YOLO("models/char.engine")