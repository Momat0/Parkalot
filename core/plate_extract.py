from core.detector import Plate
detectPlate = Plate()
def get_plate(frame):
    results = detectPlate.detect(frame)
    for result in results:
        boxes = result.boxes.xyxy.cpu().numpy()
        for box in boxes:
            x1, y1, x2, y2 = map(int, box[:4])
            return frame[y1:y2, x1:x2]      #Return plate crop
    return None