import cv2

from core.detector import Vehicle,Plate
from core.ocr_processor import ocr
from core.plate_extract import get_plate
from core.database import create_db, update_db, get_db
from core.homography import vehicle_centroids_original, track_ids_list, mapping, draw_bev
# -------------------------------
# Configuration
# -------------------------------
detectVehicle = Vehicle()
detectPlate = Plate()
        
INPUT_SOURCE = "static/shreed_photography/spbikeusethis.mp4"                     # 0 for webcam, or path to video file

FRAME_SKIP = 60                       # Run OCR every N frames per track to reduce load

create_db()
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
            cx, cy = (x1 + x2) // 2, (2 * (y2 - y1) // 3) + y1
            vehicle_centroids_original.append((cx, cy))
            track_ids_list.append(track_id)

            # Draw bounding box and label
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            v_crop=frame[y1:y2, x1:x2]
            plate_crop=get_plate(v_crop)
            # Only run OCR periodically per track
            should_ocr = (
                track_id not in track_plate_map or
                track_plate_map[track_id] == "Recognizing..." or
                track_plate_map[track_id] is None or
                frame_count - track_last_ocr_frame.get(track_id, -9999) >= FRAME_SKIP
            )

            plate_text = None
            if should_ocr and plate_crop is not None:
                ocr_result = ocr(plate_crop)
                plate_text = ocr_result
                track_plate_map[track_id] = plate_text
                track_last_ocr_frame[track_id] = frame_count

            # Get current plate from map
            plate_text = track_plate_map.get(track_id, "Recognizing...")

            # Label
            label = f"ID:{track_id} | {plate_text}"
            (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
            cv2.rectangle(frame, (x1, y1 - 20), (x1 + w, y1), (0, 255, 0), -1)
            cv2.putText(frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)

            # Update database
            current_plate = track_plate_map.get(track_id)
            update_db(track_id,current_plate)
    
    occupancy, points_bev = mapping()
    top_view=draw_bev(occupancy,points_bev)


    # Write frame to output video file
    out.write(frame)

    # Display
    cv2.imshow("Top view", top_view)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# -------------------------------
# Cleanup
# -------------------------------
cap.release()
out.release()
cv2.destroyAllWindows()

# Optional: Print final log
get_db()