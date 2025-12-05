import cv2
import numpy as np
from ultralytics import YOLO

# ============================
# STEP 1 — SELECT 4 POINTS FOR BEV
# ============================
points = []

def get_points(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        points.append((x, y))
        print(f"Point {len(points)} selected:", (x, y))

video_path = r"survelliance.mp4"
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("Error: Could not open video.")
    exit()

ret, first_frame = cap.read()
if not ret:
    print("Error: Could not read frame.")
    exit()

first_frame = cv2.resize(first_frame, (1280, 720))
temp_frame = first_frame.copy()

cv2.namedWindow("BEV Select 4 Points")
cv2.setMouseCallback("BEV Select 4 Points", get_points)

print("Click 4 points: top-left, top-right, bottom-right, bottom-left")

while True:
    show = temp_frame.copy()
    for p in points:
        cv2.circle(show, p, 5, (0, 0, 255), -1)

    cv2.imshow("BEV Select 4 Points", show)

    if len(points) == 4:
        break
    if cv2.waitKey(1) & 0xFF == 27:
        exit()

cv2.destroyWindow("BEV Select 4 Points")

src_points = np.float32(points)
dst_points = np.float32([[0, 0], [500, 0], [500, 600], [0, 600]])
M = cv2.getPerspectiveTransform(src_points, dst_points)

print("\nBEV transform saved!\n")

# ============================
# STEP 2 — DEFINE PARKING SPOTS
# ============================
parking_spots = []
current_spot = []

def get_spot(event, x, y, flags, param):
    global current_spot, parking_spots
    if event == cv2.EVENT_LBUTTONDOWN:
        current_spot.append((x, y))
        print("Spot point:", (x, y))

        if len(current_spot) == 4:
            parking_spots.append(current_spot.copy())
            print("Saved spot:", current_spot)
            current_spot.clear()

# Show first BEV frame for spot marking
bird_eye_ref = cv2.warpPerspective(first_frame, M, (500, 600))

cv2.namedWindow("Define Parking Spots")
cv2.setMouseCallback("Define Parking Spots", get_spot)

print("Click 4 points for each parking spot. Press ENTER when done.")

while True:
    temp = bird_eye_ref.copy()

    # draw completed spots
    for spot in parking_spots:
        cv2.polylines(temp, [np.array(spot, np.int32)], True, (0,255,0), 2)

    # draw current spot points
    for p in current_spot:
        cv2.circle(temp, p, 5, (0,0,255), -1)

    cv2.imshow("Define Parking Spots", temp)
    key = cv2.waitKey(1)

    if key == 13:  # ENTER
        break

cv2.destroyWindow("Define Parking Spots")

print("\nParking spots saved successfully!\n")

# ============================
# STEP 3 — YOLO MODEL
# ============================
model = YOLO("yolo11s.pt")
vehicle_classes = {2: "Car", 3: "Bike", 5: "Bus", 8: "Truck"}

def point_in_polygon(point, poly):
    """Ray-casting algorithm"""
    x, y = point
    inside = False
    n = len(poly)
    px1, py1 = poly[0]

    for i in range(n + 1):
        px2, py2 = poly[i % n]
        if y > min(py1, py2):
            if y <= max(py1, py2):
                if x <= max(px1, px2):
                    if py1 != py2:
                        xinters = (y - py1) * (px2 - px1) / (py2 - py1 + 1e-5) + px1
                    if px1 == px2 or x <= xinters:
                        inside = not inside
        px1, py1 = px2, py2

    return inside

# ============================
# STEP 4 — MAIN LOOP
# ============================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (1280, 720))
    bird_eye = cv2.warpPerspective(frame, M, (500, 600))

    # YOLO detection on BEV
    results = model(bird_eye, conf=0.5)

    # Draw parking spots & check occupancy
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
                    cv2.circle(bird_eye, (cx, cy), 5, (0, 0, 255), -1)
                    cv2.putText(
                        bird_eye, f"Spot {idx+1}: OCCUPIED",
                        (spot[0][0], spot[0][1] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2
                    )
                    break

        if not occupied:
            cv2.putText(
                bird_eye, f"Spot {idx+1}: EMPTY",
                (spot[0][0], spot[0][1] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2
            )

        cv2.polylines(bird_eye, [np.array(spot, np.int32)], True, (255,255,0), 2)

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
