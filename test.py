import cv2
import sqlite3
import datetime
import os
from core.detector import Vehicle,Plate
from core.ocr_processor import ocr
from core.plate_extract import get_plate
# -------------------------------
# Configuration
# -------------------------------
detectVehicle = Vehicle()
detectPlate = Plate()
        
INPUT_SOURCE = "static/survelliance.mp4"                     # 0 for webcam, or path to video file
DB_PATH = "data/test.db"
FRAME_SKIP = 9999                       # Run OCR every N frames per track to reduce load

# Ensure DB exists
if not os.path.exists(DB_PATH):
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE car_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            plate_number TEXT,
            track_id INTEGER UNIQUE,
            first_seen TIMESTAMP,
            last_seen TIMESTAMP
        )
    """)
    conn.close()

# Load video
cap = cv2.VideoCapture(INPUT_SOURCE)
assert cap.isOpened(), "Failed to open video source"

# Set up tracker with ByteTrack
video_path = "data/output_tracking.mp4"
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(video_path, fourcc, 20.0, (int(cap.get(3)), int(cap.get(4))))

# Tracking state
track_plate_map = {}         # track_id -> plate_number
track_last_ocr_frame = {}    # track_id -> last frame when OCR was run
frame_count = 0

print("Starting real-time processing... Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("End of stream or error.")
        break
    frame_count += 1

    # Run YOLO inference with tracking
    results = detectVehicle.track(frame,0.5)    #frame and confidence

    if results[0].boxes is not None and results[0].boxes.id is not None:
        boxes = results[0].boxes.xyxy.cpu().numpy().astype(int)
        track_ids = results[0].boxes.id.cpu().numpy().astype(int)
        confidences = results[0].boxes.conf.cpu().numpy()

        for box, track_id, conf in zip(boxes, track_ids, confidences):
            x1, y1, x2, y2 = box

            # Draw bounding box and label
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            v_crop=frame[y1:y2, x1:x2]
            plate_crop=get_plate(v_crop)
            # Only run OCR periodically per track
            should_ocr = (
                track_id not in track_plate_map or
                track_id not in track_last_ocr_frame or
                frame_count - track_last_ocr_frame[track_id] >= FRAME_SKIP or
                plate_crop is not None
            )

            plate_text = None
            if should_ocr:
                ocr_result = ocr(plate_crop)
                if len(ocr_result) > 0:
                    # Filter likely license plates: alphanumeric, length 5–10
                    for txt in ocr_result:
                        cleaned = ''.join(ch.upper() for ch in txt if ch.isalnum())
                        if 5 <= len(cleaned) <= 10 and any(c.isdigit() for c in cleaned):
                            plate_text = cleaned
                            track_plate_map[track_id] = plate_text
                            track_last_ocr_frame[track_id] = frame_count
                            break

            # Get current plate from map
            plate_text = track_plate_map.get(track_id, "Recognizing...")

            # Label
            label = f"ID:{track_id} | {plate_text}"
            (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
            cv2.rectangle(frame, (x1, y1 - 20), (x1 + w, y1), (0, 255, 0), -1)
            cv2.putText(frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)

            # Update database
            now = datetime.datetime.now()
            conn = sqlite3.connect(DB_PATH)
            cursor = conn.cursor()
            cursor.execute("SELECT first_seen FROM car_logs WHERE track_id = ?", (track_id,))
            row = cursor.fetchone()

            if row:
                cursor.execute("UPDATE car_logs SET last_seen = ? WHERE track_id = ?", (now, track_id))
            else:
                cursor.execute("""
                    INSERT INTO car_logs (plate_number, track_id, first_seen, last_seen)
                    VALUES (?, ?, ?, ?)
                """, (plate_text, track_id, now, now))
            conn.commit()
            conn.close()

    # Write frame
    out.write(frame)

    # Display
    cv2.imshow("Car & Plate Tracking", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# -------------------------------
# Cleanup
# -------------------------------
cap.release()
out.release()
cv2.destroyAllWindows()

print(f"Video saved to {video_path}")
print(f"Database updated at {DB_PATH}")

# Optional: Print final log
conn = sqlite3.connect(DB_PATH)
for row in conn.execute("SELECT * FROM car_logs"):
    print(row)
conn.close()