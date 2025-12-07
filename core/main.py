import cv2
import numpy as np
from ultralytics import YOLO
from core.slot_detector import point_in_polygon
from utils.draw_utils import layout_base, drawspots

model = YOLO("models/yolo11s.pt")
vehicle_classes = {2: "Car", 3: "Bike", 5: "Bus", 8: "Truck"}

video_path = r"static/survelliance.mp4"
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("Error: Could not open video.")
    exit()

ret, first_frame = cap.read()
if not ret:
    print("Error: Could not read frame.")
    exit()

spot_data=np.load('data/saved_spots.npz')
parking_spots=spot_data['spots'].tolist()
h_data=np.load('data/homography_data.npz')
M=h_data['H']
# ============================
# STEP 4 — MAIN LOOP
# ============================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (1280, 720))
    bird_eye = cv2.warpPerspective(frame, M, (500, 600))
    top_view = layout_base.copy()
    # YOLO detection on BEV
    results = model(bird_eye, conf=0.5)

    # Draw parking spots & check occupancy
    occupancy = [False] * len(parking_spots)
    for idx, spot in enumerate(parking_spots):
        occupied = False

        for result in results:
            for box in result.boxes:
                cls = int(box.cls[0])
                if cls not in vehicle_classes:
                    continue

                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

                if point_in_polygon((cx, cy), spot):
                    occupied = True
                    cv2.circle(top_view, (cx, cy), 5, (0, 0, 255), -1)
                    cv2.putText(
                        top_view, f"Spot {idx+1}: OCCUPIED",
                        (int(spot[0][0]), int(spot[0][1] - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2
                    )
                    break
        occupancy[idx] = occupied

        if not occupied:
            cv2.putText(
                top_view, f"Spot {idx+1}: EMPTY",
                (int(spot[0][0]), int(spot[0][1] - 10)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2
            )

        # cv2.polylines(top_view, [np.array(spot, np.int32)], True, (255,255,0), 2)
    drawspots(parking_spots,occupancy,top_view)
    # Draw YOLO boxes
    for result in results:
        for box in result.boxes:
            cls = int(box.cls[0])
            if cls not in vehicle_classes:
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0])
            label = f"{vehicle_classes[cls]} {float(box.conf[0]):.2f}"

            cv2.rectangle(bird_eye, (x1, y1), (x2, y2), (0,255,0), 2)
            cv2.putText(bird_eye, label, (x1, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,255), 2)

    cv2.imshow("Parking Detection (BEV)", bird_eye)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
