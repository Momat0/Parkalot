from ultralytics import YOLO
import torch
import cv2
import numpy as np
import os

# -------------------------------
# Configuration
# -------------------------------
VIDEO_SOURCE = 'video.mp4'

# CHECK IF FILE EXISTS
if not os.path.exists(VIDEO_SOURCE):
    print(f"❌ File not found: {os.path.abspath(VIDEO_SOURCE)}")
    print("Files in current folder:", os.listdir("."))
    exit()

ROOM_WIDTH, ROOM_HEIGHT = 600, 400
SOURCE_POINTS = []
DEST_POINTS = [
    [0, 0],
    [ROOM_WIDTH - 1, 0],
    [ROOM_WIDTH - 1, ROOM_HEIGHT - 1],
    [0, ROOM_HEIGHT - 1]
]
HOMOGRAPHY_MATRIX = None
CALIBRATED = False

# 🔁 Try using yolov8n.pt instead — "yolo11n.pt" may not exist
MODEL_NAME = "yolo11n.pt"  # Changed from yolo11n.pt

# COCO class IDs for vehicles
CLASS_NAMES = {2: "Car", 5: "Bus", 7: "Truck"}
VEHICLE_CLASSES = [2, 5, 7]

COLORS = {
    2: (0, 255, 0),   # Car: Green
    5: (255, 0, 0),   # Bus: Blue
    7: (0, 0, 255)    # Truck: Red
}

# Mouse callback
def mouse_callback(event, x, y, flags, param):
    global SOURCE_POINTS
    if event == cv2.EVENT_LBUTTONDOWN and len(SOURCE_POINTS) < 4:
        SOURCE_POINTS.append([x, y])
        cv2.circle(param, (x, y), 8, (0, 255, 0), -1)
        cv2.putText(param, f"P{len(SOURCE_POINTS)}", (x+10, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.imshow("Calibration", param)
        print(f"✅ Point {len(SOURCE_POINTS)}: ({x}, {y})")

# Homography calibration function
def calibrate_homography(frame):
    global HOMOGRAPHY_MATRIX, CALIBRATED
    if frame is None or frame.size == 0:
        print("❌ Invalid frame passed to calibrate_homography!")
        return False

    print(f"🖼️ Frame shape: {frame.shape}, dtype: {frame.dtype}")
    clone = frame.copy()
    cv2.namedWindow("Calibration")
    cv2.setMouseCallback("Calibration", mouse_callback, clone)

    print("\n📌 Instructions:")
    print("1. Click 4 points on the parking floor (clockwise)")
    print("2. Or press 'c' to continue (must have 4 points)\n")

    while True:
        cv2.imshow("Calibration", clone)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('c'):
            break
        elif key == ord('q'):
            return False

    if len(SOURCE_POINTS) != 4:
        print(f"❌ Need 4 points. You selected {len(SOURCE_POINTS)}.")
        return False

    src_pts = np.array(SOURCE_POINTS, dtype=np.float32)
    dst_pts = np.array(DEST_POINTS, dtype=np.float32)
    H, status = cv2.findHomography(src_pts, dst_pts)

    if H is None:
        print("❌ Homography computation FAILED! Check point alignment.")
        return False

    HOMOGRAPHY_MATRIX = H
    CALIBRATED = True
    print("✅ Homography Matrix:\n", H)
    cv2.destroyWindow("Calibration")
    return True

# Project point
def project_point(x, y):
    pt = np.array([[x, y]], dtype=np.float32)
    pt = np.expand_dims(pt, axis=0)
    try:
        transformed = cv2.perspectiveTransform(pt, HOMOGRAPHY_MATRIX)
        px, py = int(transformed[0,0,0]), int(transformed[0,0,1])
        print(f"📍 ({x},{y}) → Proj: ({px},{py})")  # DEBUG PRINT
        return px, py
    except Exception as e:
        print("🚨 Projection error:", e)
        return -1, -1

# Main loop
def main():
    cap = cv2.VideoCapture(VIDEO_SOURCE)

    # Check if video opened
    if not cap.isOpened():
        print(f"❌ Cannot open video: {VIDEO_SOURCE}")
        print("OpenCV Backend Error? Try another format.")
        exit()

    # Read first frame for calibration
    ret, frame = cap.read()
    if not ret:
        print("❌ Failed to read first frame.")
        print("Possible causes:")
        print(" - File corrupted")
        print(" - Unsupported codec")
        print(" - Camera busy")
        available_codecs = ["mp4v", "avc1", "h264", "HFYU"]
        print("Try re-encoding with: ffmpeg -i video.mp4 -c:v libx264 -pix_fmt yuv420p new_video.mp4")
        cap.release()
        exit()

    print(f"🎥 First frame loaded: Shape={frame.shape}, Dtype={frame.dtype}")

    # --- CALIBRATION ---
    success = calibrate_homography(frame)
    if not success:
        print("🛑 Calibration failed.")
        cap.release()
        cv2.destroyAllWindows()
        exit()

    # Load YOLO model
    try:
        print(f"🔽 Loading model: {MODEL_NAME}")
        model = YOLO(MODEL_NAME)
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print(f"🚀 Using device: {device.upper()}")
    except Exception as e:
        print("❌ Model load failed:", e)
        print("💡 If 'yolo11n.pt' is custom, make sure it exists.")
        print("🔧 Try: MODEL_NAME = 'yolov8n.pt'")
        exit()

    # --- MAIN LOOP ---
    frame_count = 0
    detection_count = 0

    while True:
        ret, frame = cap.read()
        frame_count += 1

        if not ret:
            print(f"⏹️ End of stream at frame {frame_count}")
            break

        print(f"🎬 Processing frame {frame_count} | Shape: {frame.shape}")  # NEW

        # Reset top view
        top_view = np.ones((ROOM_HEIGHT, ROOM_WIDTH, 3), dtype=np.uint8) * 220

        # Run YOLO
        try:
            results = model(frame, classes=VEHICLE_CLASSES, conf=0.5, device=device, verbose=False)
        except Exception as e:
            print("🤖 YOLO inference error:", e)
            continue

        detected = False
        for result in results:
            boxes = result.boxes.xyxy.cpu().numpy()
            clss = result.boxes.cls.cpu().numpy()
            confs = result.boxes.conf.cpu().numpy()

            for box, cls_id, conf in zip(boxes, clss, confs):
                x1, y1, x2, y2 = map(int, box)
                label = CLASS_NAMES.get(int(cls_id), "Vehicle")
                color = COLORS.get(int(cls_id), (128, 128, 128))

                # Draw on original
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, f"{label} {conf:.2f}", (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

                # Bottom center = approximate tire position
                fx, fy = x1 + (x2 - x1)//2, y2

                if fy > frame.shape[0] * 0.3:  # Lower half
                    proj_x, proj_y = project_point(fx, fy)

                    if 0 <= proj_x < ROOM_WIDTH and 0 <= proj_y < ROOM_HEIGHT:
                        cv2.circle(top_view, (proj_x, proj_y), 10, color, -1)
                        cv2.putText(top_view, label, (proj_x + 10, proj_y - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
                        detected = True
                    else:
                        print(f"⚠️ Out of bounds: ({proj_x}, {proj_y})")

        print(f"📊 Detections: {len(boxes) if 'boxes' in locals() else 0}, Detected: {detected}")

        # Show windows
        cv2.imshow("📹 Original View", frame)
        cv2.imshow("🗺️ Top-Down Map", top_view)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('r'):
            global SOURCE_POINTS
            SOURCE_POINTS = []
            print("🔄 Recalibrating...")
            ret_temp, temp_frame = cap.read()
            if ret_temp:
                calibrate_homography(temp_frame)
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_count)  # Go back
            else:
                print("Can't get frame for recalibration.")

    cap.release()
    cv2.destroyAllWindows()
    print("👋 Clean exit.")

if __name__ == "__main__":
    main()
