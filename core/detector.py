from ultralytics import YOLO

class VehiclePlateDetector:
    def __init__(self, model_path="models/yolo11n.pt"):
        self.model = YOLO(model_path)

    def detect(self, frame):
        results = self.model(frame, conf=0.5)
        return results.xyxy[0].cpu().numpy()  # [x1,y1,x2,y2,conf,cls]
