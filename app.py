import cv2
import threading
import time
import numpy as np
from flask import Flask, render_template, Response, jsonify
from core.detector import Vehicle, Plate
from core.tracker import Tracker
from core.ocr_processor import NepaliOCR
from core.homography import get_homography_matrix, image_to_world
from core.database import log_entry, get_all_vehicles
from utils.draw_utils import draw_ui_overlay

# Initialize Flask app
app = Flask(__name__)

# Global variables
latest_frame = None
parking_data = {
    "vehicles": [],
    "free_slots": 10,
    "total_slots": 15
}

video_path = r"survelliance.mp4"
cap = cv2.VideoCapture(video_path)

# Load models
detectVehicle = Vehicle()
detectPlate = Plate()
tracker = Tracker()
ocr = NepaliOCR()

# Parking slot definitions (example: list of center points in world coordinates)
SLOT_POSITIONS = [(i * 2, j * 3) for i in range(3) for j in range(5)]  # 15 slots
TOLERANCE = 1.0  # Distance tolerance to match vehicle to slot

h_data=np.load('data/homography_data.npz')
H=h_data['H']

def start_processing():
    """Background thread for video processing"""
    global latest_frame, parking_data

    while True:
        ret, frame = cap.read()
        if not ret:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # Loop video
            continue

        # Detect vehicles
        detections = detectVehicle.detect(frame)

        # Filter only vehicles (class 2 = car in COCO)
        vehicle_dets = []
        plate_dets = []
        for det in detections:
            x1, y1, x2, y2, conf, cls_id = det
            vehicle_dets.append([[x1, y1, x2 - x1, y2 - y1], conf])
            vehicle_img = frame[y1:y2, x1:x2]
            platedats=detectPlate.detect(vehicle_img)
            for platedat in platedats:
                boxes = platedat.boxes.xyxy.cpu().numpy().astype(int)
                for box in boxes:
                    x1, y1, x2, y2 = box
                    cropped_plate = frame[y1:y2, x1:x2]
            

        # Update tracker
        tracks = tracker.update_tracks(vehicle_dets, frame=frame)
        current_vehicles = []

        for track in tracks:
            if not track.is_confirmed():
                continue

            # Get bounding box
            ltrb = track.to_ltrb()
            x1, y1, x2, y2 = map(int, ltrb)
            cx, cy = int((x1 + x2) / 2), int(y1+(3*(y2-y1)/4))  # Bottom center

            # Homography mapping
            wx, wy = image_to_world(cx, cy, H)

            # OCR on plate (simplified: assume we have a cropped plate)
            plate_text = "Unknown"
            plate_text = ocr.recognize_plate(cropped_plate)
             

            # Match to nearest slot
            matched_slot = None
            for i, (sx, sy) in enumerate(SLOT_POSITIONS):
                if abs(wx - sx) < TOLERANCE and abs(wy - sy) < TOLERANCE:
                    matched_slot = f"Slot {i+1}"
                    break

            # Log new entry
            vehicle_id = f"V{track.track_id}"
            current_vehicles.append({
                "id": vehicle_id,
                "plate": plate_text,
                "position": (round(wx, 2), round(wy, 2)),
                "slot": matched_slot or "Moving",
                "timestamp": time.strftime("%H:%M:%S")
            })

            # Log to database (only on first detection)
            log_entry(plate_text, (wx, wy))

        # Update global data
        parking_data["vehicles"] = current_vehicles
        parking_data["free_slots"] = len(SLOT_POSITIONS) - len([v for v in current_vehicles if "Slot" in v["slot"]])

        # Draw UI overlay
        output_frame = draw_ui_overlay(frame.copy(), current_vehicles, H)
        latest_frame = cv2.imencode('.jpg', output_frame)[1].tobytes()


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/kiosk')
def kiosk():
    return render_template('kiosk.html')


@app.route('/video_feed')
def video_feed():
    return Response(
        generate_frames(),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )


def generate_frames():
    while True:
        global latest_frame
        if latest_frame is not None:
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + latest_frame + b'\r\n')
        time.sleep(0.1)


@app.route('/data')
def get_data():
    return jsonify(parking_data)


@app.route('/search')
def search_vehicle():
    plate_query = request.args.get('plate', '').lower()
    results = [v for v in parking_data["vehicles"] if plate_query in v["plate"].lower()]
    return jsonify(results)


if __name__ == '__main__':
    # Start background processing thread
    thread = threading.Thread(target=start_processing, daemon=True)
    thread.start()

    # Run Flask app
    app.run(debug=False, threaded=True)