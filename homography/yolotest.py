import cv2
import numpy as np
from ultralytics import YOLO

# Test inputs
cap = cv2.VideoCapture(1)  # Change to your source
model = YOLO("yolo11n.pt")

while True:
    ret, frame = cap.read()
    if not ret:
        print("No frame!")
        break

    # Run YOLO
    results = model(frame, classes=[1], conf=0.5)

    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

    cv2.imshow("Test", frame)
    if cv2.waitKey(100) == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
