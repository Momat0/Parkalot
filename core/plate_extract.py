from core.detector import Plate
detectPlate = Plate()

def get_plate(frame):
    results = detectPlate.detect(frame)
    if not results or len(results) == 0:
        return None
    result = results[0]  # Single frame → single result
    if result.boxes is None or len(result.boxes) == 0:
        return None
    # Get the most confident plate
    boxes = result.boxes
    best_box = boxes[boxes.conf.argmax()]  # highest confidence
    x1, y1, x2, y2 = map(int, best_box.xyxy[0].cpu().numpy())
    return frame[y1:y2, x1:x2]