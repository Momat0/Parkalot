import cv2
import numpy as np
import os
from dotenv import load_dotenv

load_dotenv()

# ============================
# STEP 1 — SELECT 4 POINTS FOR BEV
# ============================
points = []

def get_points(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        points.append((x, y))
        print(f"Point {len(points)} selected:", (x, y))

video_path = os.getenv('VIDEO_PATH')
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("Error: Could not open video.")
    exit()

ret, first_frame = cap.read()
if not ret:
    print("Error: Could not read frame.")
    exit()

print("Shape[1]=",first_frame.shape[1],"Shape[0]=",first_frame.shape[0])
#first_frame = cv2.resize(first_frame, (1280, 720))
temp_frame = cv2.resize(first_frame, (1280, 720))
scale_frame_x=first_frame.shape[1]/1280
scale_frame_y=first_frame.shape[0]/720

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
points_scaled = [
    (int(x * scale_frame_x), int(y * scale_frame_y))
    for (x, y) in points
]
src_points = np.float32(points_scaled)
dst_points = np.float32([[0, 0], [500, 0], [500, 600], [0, 600]])
M = cv2.getPerspectiveTransform(src_points, dst_points)

print("\nBEV transform saved!\n")

os.makedirs('data', exist_ok=True)
np.savez('data/homography_data.npz',
         H=M,
         src_points=src_points,
         dst_points=dst_points)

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
print(parking_spots)
spots_array = np.array(parking_spots,dtype=np.int32)
np.savez('data/saved_spots.npz',spots=spots_array)