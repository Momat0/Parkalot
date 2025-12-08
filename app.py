import cv2
import threading
import time
import numpy as np
from flask import Flask, render_template, Response, jsonify, request
from core.detector import Vehicle, Plate
from core.tracker import Tracker
from core.ocr_processor import NepaliOCR
from core.homography import get_homography_matrix, image_to_world
from core.database import log_entry, get_all_vehicles
from utils.draw_utils import draw_ui_overlay
from core.iou import calculate_iou

# Initialize Flask app
app = Flask(__name__)

# Global variables
latest_frame = None
parking_data = {
    "vehicles": [],
    "free_slots": 10,
    "total_slots": 15
}
data_lock = threading.Lock()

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
spot_data=np.load('data/saved_spots.npz')
parking_spots=spot_data['spots'].tolist()
spot_occupancy = [False] * len(parking_spots)

# Global occupancy status
spot_occupancy = [False] * len(parking_spots)  # False = empty, True = occupied


def point_in_polygon(point, poly):
    """Ray-casting algorithm to check if point is inside polygon"""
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
                        xinters = (y - py1) * (px2 - px1) / (py2 - py1 + 1e-8) + px1
                    if px1 == px2 or x <= xinters:
                        inside = not inside
        px1, py1 = px2, py2
    return inside


def update_slot_occupancy(tracked_vehicles, H, top_view=None):
    """
    Update which slots are occupied based on tracked vehicle positions.
    Optionally draw results on top_view.
    """
    global spot_occupancy

    # Reset occupancy
    spot_occupancy = [False] * len(parking_spots)

    # For each tracked vehicle, map its position and check slots
    for vehicle in tracked_vehicles:
        wx, wy = vehicle["position"]  # Already in world coordinates

        for idx, spot in enumerate(parking_spots):
            if point_in_polygon((wx, wy), spot):
                spot_occupancy[idx] = True
                break  # One vehicle per spot

    # Optional: Draw schematic top view
    if top_view is not None:
        for idx, spot in enumerate(parking_spots):
            color = (0, 0, 255) if spot_occupancy[idx] else (0, 255, 0)
            pts = np.array([(int(x), int(y)) for x, y in spot], np.int32).reshape((-1, 1, 2))
            cv2.polylines(top_view, [pts], True, color, 2)
            status = "OCCUPIED" if spot_occupancy[idx] else "EMPTY"
            cv2.putText(
                top_view, f"Spot {idx+1}: {status}",
                (int(spot[0][0]), int(spot[0][1]) - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1
            )

def start_processing():
    """Background thread for video processing"""
    global latest_frame, parking_data

    while True:
        ret, frame = cap.read()
        if not ret:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            continue

        # Step 1: Detect vehicles
        vehicle_results = detectVehicle.detect(frame)  # Assume returns xyxy format
        vehicle_dets = []

        current_vehicles = []

        for det in vehicle_results:
            x1v, y1v, x2v, y2v, conf_v, cls_id_v = det
            if int(cls_id_v) != 2:  # Skip if not car
                continue

            # Save for tracking (ltrb format expected by DeepSORT)
            vehicle_dets.append([[x1v, y1v, x2v - x1v, y2v - y1v], conf_v])

            # Crop vehicle region
            vehicle_img = frame[int(y1v):int(y2v), int(x1v):int(x2v)]

            # Step 2: Detect plate within vehicle
            plate_results = detectPlate.detect(vehicle_img)

            plate_text = "Unknown"
            cx_plate_abs, cy_plate_abs = None, None

            if len(plate_results) > 0:
                for p_det in plate_results:
                    x1p, y1p, x2p, y2p, conf_p, _ = p_det
                    if conf_p < 0.5:
                        continue

                    # Map plate coordinates back to full-frame
                    x1p_full = int(x1v + x1p)
                    y1p_full = int(y1v + y1p)
                    x2p_full = int(x1v + x2p)
                    y2p_full = int(y1v + y2p)

                    # Crop plate in full frame space
                    cropped_plate = frame[y1p_full:y2p_full, x1p_full:x2p_full]

                    # Run OCR
                    plate_text = ocr.recognize_plate(cropped_plate)

                    # Optional: store absolute center of plate for visualization
                    cx_plate_abs = int((x1p_full + x2p_full) / 2)
                    cy_plate_abs = int(y2p_full)
                    break  # Use first valid plate

            # Store for later association with tracker
            current_vehicles.append({
                "bbox": [x1v, y1v, x2v, y2v],
                "plate": plate_text,
                "plate_pos": (cx_plate_abs, cy_plate_abs),
                "conf": conf_v
            })

        # Step 3: Update Tracker
        detections_for_tracker = [[v["bbox"][:4], v["conf"]] for v in current_vehicles]
        tracks = tracker.update_tracks(detections_for_tracker, frame=frame)

        updated_vehicles = []

        for track in tracks:
            if not track.is_confirmed():
                continue

            ltrb = track.to_ltrb()
            tx1, ty1, tx2, ty2 = map(int, ltrb)
            tcx = int((tx1 + tx2) / 2)
            tcy = int(ty2)  # Bottom center

            # Homography mapping
            wx, wy = image_to_world(tcx, tcy, H)

            # Find matching detected vehicle (by IOU or proximity)
            matched_vehicle = None
            best_iou = 0.0
            for det_vehicle in current_vehicles:
                dx1, dy1, dx2, dy2 = det_vehicle["bbox"]
                iou = calculate_iou([tx1, ty1, tx2, ty2], [dx1, dy1, dx2, dy2])
                if iou > best_iou and iou > 0.3:
                    best_iou = iou
                    matched_vehicle = det_vehicle

            plate_text = matched_vehicle["plate"] if matched_vehicle else "Unknown"
         

            

            # Now update parking_data
            with data_lock:
                parking_data["vehicles"] = updated_vehicles
                parking_data["free_slots"] = spot_occupancy.count(False)
                parking_data["total_slots"] = len(spot_occupancy)
                parking_data["occupancy"] = [
                    {"id": f"Spot {i+1}", "status": "Occupied" if occupied else "Empty"}
                    for i, occupied in enumerate(spot_occupancy)
                ]

            vehicle_id = f"V{track.track_id}"
            updated_vehicles.append({
                "id": vehicle_id,
                "plate": plate_text,
                "position": (round(wx, 2), round(wy, 2)),
                "slot": matched_slot or "Moving",
                "timestamp": time.strftime("%H:%M:%S")
            })

            # Log only once per entry
            if track.time_since_update == 0:  # New appearance
                log_entry(plate_text, (wx, wy))
        
        # Create blank top-down schematic (optional)
        top_view = np.zeros((600, 800, 3), dtype=np.uint8)  # Or load background map

        # Update slot occupancy and optionally visualize
        update_slot_occupancy(updated_vehicles, H, top_view=top_view)
        
        # Update global data
        parking_data["vehicles"] = updated_vehicles
        parking_data["free_slots"] = spot_occupancy.count(False)

        # Draw UI overlay
        output_frame = draw_ui_overlay(frame.copy(), updated_vehicles, H)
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

@app.route('/slots')
def get_slots():
    return jsonify({
        "occupancy": parking_data["occupancy"],
        "free_count": parking_data["free_slots"]
    })

if __name__ == '__main__':
    # Start background processing thread
    thread = threading.Thread(target=start_processing, daemon=True)
    thread.start()

    # Run Flask app
    app.run(debug=False, threaded=True)