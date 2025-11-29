from ultralytics import YOLO
import torch
import cv2
import numpy as np

# -------------------------------
# Configuration
# -------------------------------
VIDEO_SOURCE = 'animated.mp4'  # Use webcam or path to video
ROOM_WIDTH, ROOM_HEIGHT = 800, 700
SOURCE_POINTS = []
DEST_POINTS = [
    [0,   0],       # TL — near corner (camera side)
    [300, 0],       # TR — near side wall
    [300, 500],     # BR — far end of room
    [0,   500]      # BL — far back wall
]
MARGIN_X, MARGIN_Y = 50, 50
DEST_POINTS = [[x + MARGIN_X, y + MARGIN_Y] for x,y in DEST_POINTS]
HOMOGRAPHY_MATRIX = None
CALIBRATED = False

# Load YOLOv8 model (uses GPU automatically if available)
model = YOLO("best.pt")  # Lightweight; other options: yolov8s.pt, yolov8m.pt


# Mouse callback (same as before)
def mouse_callback(event, x, y, flags, param):
    global SOURCE_POINTS
    if event == cv2.EVENT_LBUTTONDOWN and len(SOURCE_POINTS) < 4:
        SOURCE_POINTS.append([x, y])
        cv2.circle(param, (x, y), 5, (0, 255, 0), -1)
        cv2.imshow("Calibration", param)
        print(f"Point {len(SOURCE_POINTS)}: ({x}, {y})")

# Homography calibration function
def calibrate_homography(frame):
    global HOMOGRAPHY_MATRIX, CALIBRATED
    clone = frame.copy()
    cv2.namedWindow("Calibration")
    cv2.setMouseCallback("Calibration", mouse_callback, clone)

    print("Click 4 points on floor (clockwise: top-left, top-right, bottom-right, bottom-left). Press 'c' when done.")

    while True:
        cv2.imshow("Calibration", clone)
        if cv2.waitKey(1) & 0xFF == ord('c') or len(SOURCE_POINTS) == 4:
            break

    cv2.destroyWindow("Calibration")

    if len(SOURCE_POINTS) != 4:
        print("Need exactly 4 points!")
        return False

    src_pts = np.array(SOURCE_POINTS, dtype=np.float32)
    dst_pts = np.array(DEST_POINTS, dtype=np.float32)
    H, _ = cv2.findHomography(src_pts, dst_pts)
    HOMOGRAPHY_MATRIX = H
    CALIBRATED = True
    print("Homography matrix computed.")
    return True

# Project point using homography
def project_point(x, y):
    pt = np.array([[x, y]], dtype=np.float32)
    pt = np.expand_dims(pt, axis=0)
    transformed = cv2.perspectiveTransform(pt, HOMOGRAPHY_MATRIX)
    return int(transformed[0, 0, 0]), int(transformed[0, 0, 1])

# Main loop
def main():
    cap = cv2.VideoCapture(VIDEO_SOURCE)
    ret, frame = cap.read()
    if not ret:
        print("Failed to read video stream.")
        return

    # Calibration
    success = calibrate_homography(frame)
    if not success:
        cap.release()
        cv2.destroyAllWindows()
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Create top-down map (light gray background)
        top_view = np.ones((ROOM_HEIGHT, ROOM_WIDTH, 3), dtype=np.uint8) * 220

        # Run YOLO inference (only on cars)
        results = model(frame, classes=[0], conf=0.6, device=0 if torch.cuda.is_available() else 'cpu')  # GPU if available

        # Process detections
        for result in results:
            boxes = result.boxes.xyxy.cpu().numpy()  # Bounding boxes
            confidences = result.boxes.conf.cpu().numpy()

            for i, (box, conf) in enumerate(zip(boxes, confidences)):
                x1, y1, x2, y2 = map(int, box)
                w = x2 - x1
                h = x2 - x1

                # Draw bounding box and confidence
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
                cv2.putText(frame, f'Car {conf:.2f}', (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)

                # Estimate foot position: bottom center of bbox
                foot_x = x1 + w // 2
                foot_y = y2  # Bottom edge = approximate foot level

                # Optional: Filter based on vertical position (lower part of image)
                if foot_y > frame.shape[0] * 0.5:
                    try:
                        proj_x, proj_y = project_point(foot_x, foot_y)

                        # Keep within bounds
                        proj_x = np.clip(proj_x, 0, ROOM_WIDTH - 1)
                        proj_y = np.clip(proj_y, 0, ROOM_HEIGHT - 1)

                        # Draw red dot and label
                        cv2.circle(top_view, (proj_x, proj_y), 10, (0, 0, 255), -1)
                        cv2.putText(top_view, 'Car', (proj_x + 10, proj_y - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
                    except Exception as e:
                        print("Projection error:", e)

        # Show both views
        cv2.imshow("Original View", frame)
        cv2.imshow("Top-Down Map", top_view)

        key = cv2.waitKey(50) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('r'):  # Recalibrate
            global SOURCE_POINTS
            SOURCE_POINTS = []
            calibrate_homography(frame)

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
