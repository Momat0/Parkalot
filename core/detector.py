from ultralytics import YOLO

class Vehicle:
    def __init__(self, model_path="models/yolo11n.pt"):
        self.model = YOLO(model_path)

    def detect(self, frame):
        results = self.model(frame, classes=[2,3,5,7], conf=0.5)
        return results.xyxy[0].cpu().numpy()  # [x1,y1,x2,y2,conf,cls]
    
    def track(self,frame,confidence):
        results = self.model.track(frame, persist=True, classes=[2,3,5,7], conf=confidence, show=False, tracker="models/tracker_configs/bytetrack.yaml")
        return results

class Plate:
    def __init__(self, model_path="models/plate.pt"):
        self.model = YOLO(model_path)

    def detect(self, frame):
        results = self.model(frame, conf=0.5)
        return results  # [x1,y1,x2,y2,conf,cls]
    
class Character:
    def __init__(self, model_path="models/char.pt"):
        self.model = YOLO(model_path)
        
    def detect(self,frame):
        results = self.model(frame, conf=0.5)
        return results