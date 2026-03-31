import os
from dotenv import load_dotenv
import cv2
import time
import threading
import signal
import sys
import datetime
from flask import Flask, render_template, Response, jsonify, request, redirect, url_for
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user,current_user
from core.detector import Vehicle,Plate
from core.ocr_pipeline.ocr_processor import ocr
from core.plate_extract import get_plate
from core.database import create_db, update_db, get_db, get_record, db_cleanup, search_plates, mark_departed    
from core.homography import mapping, draw_bev
from core.qrgen import generate_emvco_qr, generate_qr_image

# Initialize Flask app
app = Flask(__name__)

detectVehicle = Vehicle()
detectPlate = Plate()

load_dotenv()
INPUT_SOURCE = os.getenv("VIDEO_PATH")  # 0 for webcam, or path to video file

FRAME_SKIP = 60                       # Run OCR every N frames per track to reduce load

PARKING_RATE_PER_MIN = 2.0   # NPR per minute — adjust as needed
MERCHANT_ID    = "PARKINGKIOSK01"
MERCHANT_NAME  = "Parking Kiosk"
CITY           = "Kathmandu"
track_slot_dwell  = {}   # track_id -> consecutive frames in current slot
track_slot_confirmed = {} # track_id -> slot_id that has been confirmed as parked
DWELL_THRESHOLD = 90 

app.secret_key = 'nVYk1Y3dR2Zr9uH5tQf8XwLzC0Bv4sA7'  # Change this to a random secret key in production
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'login'

# Simple user class (replace with DB users later)
class User(UserMixin):
    def __init__(self, id):
        self.id = id

users = {'admin': {'password': 'password'}}  # Demo; hash passwords in production

@login_manager.user_loader
def load_user(user_id):
    return User(user_id)

create_db()
# Load video
cap = cv2.VideoCapture(INPUT_SOURCE)
assert cap.isOpened(), "Failed to open video source"

# Tracking state
track_plate_map = {}         # track_id -> plate_number
track_last_ocr_frame = {}    # track_id -> last frame when OCR was run
frame_count = 0
latest_frame = None
h_slot_num=None

# Detect if source is a live camera or a video file
#IS_LIVE = isinstance(INPUT_SOURCE, int) or str(INPUT_SOURCE).isdigit()
IS_LIVE = True
def get_frame_timestamp():
    """Return timestamp based on source type:
    - Video file: use video's internal position (unaffected by processing lag)
    - Live camera: use wall clock time
    """
    if IS_LIVE:
        return datetime.datetime.now()
    else:
        # CAP_PROP_POS_MSEC gives elapsed video time in milliseconds
        ms = cap.get(cv2.CAP_PROP_POS_MSEC)
        # Use a fixed epoch + video offset so timestamps are meaningful
        epoch = datetime.datetime(2026, 4, 1)
        return epoch + datetime.timedelta(milliseconds=ms)

def signal_handler(_sig, _frame):
    print('\nKeyboard Interrupt was detected.')
    db_cleanup()
    sys.exit(0)

def start_processing():
    """Background thread for video processing"""
    global latest_frame, frame_count, h_slot_num, raw_frame
    while True:
        vehicle_centroids_original = []
        vehicle_class_ids = []
        if IS_LIVE:
            # Drain the buffer — grab all pending frames, only keep the latest
            ret = False
            for _ in range(2):   # flush up to 5 buffered frames
                ret, latest = cap.read()
                if ret:
                    frame = latest
            if not ret:
                print("Camera read failed.")
                break
        else:
            ret, frame = cap.read()
            if not ret:
                print("End of stream — serving last frame.")
                break
        frame_count += 1
        frame_ts =get_frame_timestamp()

        # Run YOLO inference with tracking
        results = detectVehicle.track(frame,0.5)    #frame and confidence

        if results[0].boxes is not None and results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy().astype(int)
            track_ids = results[0].boxes.id.cpu().numpy().astype(int)
            confidences = results[0].boxes.conf.cpu().numpy()

            boxes_to_draw = []

            for box, track_id, conf in zip(boxes, track_ids, confidences):
                x1, y1, x2, y2 = box
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                vehicle_centroids_original.append((cx, cy))

                class_id = int(results[0].boxes.cls.cpu().numpy()[list(track_ids).index(track_id)])
                vehicle_class_ids.append(class_id)

                # Draw bounding box and label
                v_crop=frame[y1:y2, x1:x2].copy()
                plate_crop=get_plate(v_crop)
                # Only run OCR periodically per track
                should_ocr = (
                    track_id not in track_plate_map or
                    track_plate_map.get(track_id, {}).get('plate_text') in (None, 'Recognizing...') or
                    frame_count - track_last_ocr_frame.get(track_id, -9999) >= FRAME_SKIP
                )
                _,_,slot_raw=mapping([(cx,cy)],True,True)
                try:
                    slot = int(slot_raw) if slot_raw is not None else 9999
                except (ValueError, TypeError):
                    slot = 9999
                plate_text = None

                if should_ocr and plate_crop is not None:
                    plate_text = ocr(plate_crop)
                    track_last_ocr_frame[track_id] = frame_count

                    if plate_text and plate_text.strip() and "Recognizing" not in str(plate_text):
                        if track_id not in track_plate_map:
                            track_plate_map[track_id] = {
                                'plate_text': plate_text,
                                'slot_id': slot,
                                'votes': {plate_text: 1}
                            }
                        else:
                            # Increment vote for this reading
                            votes = track_plate_map[track_id].setdefault('votes', {})
                            votes[plate_text] = votes.get(plate_text, 0) + 1

                            # Pick the most frequently seen plate
                            best_plate = max(votes, key=votes.get)
                            track_plate_map[track_id]['plate_text'] = best_plate
                            track_plate_map[track_id]['slot_id']    = slot
                    else:
                        # No valid reading yet — initialise if needed
                        if track_id not in track_plate_map:
                            track_plate_map[track_id] = {
                                'plate_text': 'Recognizing...',
                                'slot_id': slot,
                                'votes': {}
                            }

                # Get current plate from map
                plate_text = track_plate_map.get(track_id,{}).get('plate_text', "Recognizing...")
                boxes_to_draw.append((x1, y1, x2, y2, track_id, plate_text))

                # Update database
                # ── Dwell time check before logging to DB ──
                 # frames before a vehicle is considered parked

                current_slot = track_plate_map.get(track_id, {}).get('slot_id', 9999)

                if current_slot != 9999:
                    # Vehicle is inside a slot — increment dwell counter
                    if track_slot_dwell.get(track_id, {}).get('slot') == current_slot:
                        track_slot_dwell[track_id]['count'] += 1
                    else:
                        # Vehicle moved to a new slot — reset counter
                        track_slot_dwell[track_id] = {'slot': current_slot, 'count': 1}

                    # Only log to DB once dwell threshold is reached
                    if track_slot_dwell[track_id]['count'] >= DWELL_THRESHOLD:
                        confirmed_slot = track_slot_confirmed.get(track_id)

                        # If vehicle just confirmed a new slot, mark old slot as departed
                        if confirmed_slot != current_slot and confirmed_slot is not None:
                            mark_departed(track_id,frame_ts)

                        track_slot_confirmed[track_id] = current_slot
                        current_plate = track_plate_map.get(track_id, {}).get('plate_text')
                        update_db(track_id, current_plate, current_slot,frame_ts)
                else:
                    # Vehicle not in any slot — if it was confirmed somewhere, mark departed
                    if track_id in track_slot_confirmed:
                        mark_departed(track_id,frame_ts)
                        del track_slot_confirmed[track_id]
                    # Reset dwell counter
                    track_slot_dwell[track_id] = {'slot': None, 'count': 0}
        
            for (x1, y1, x2, y2, track_id, plate_text) in boxes_to_draw:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                label = f"ID:{track_id} | {plate_text}"
                (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
                cv2.rectangle(frame, (x1, y1 - 20), (x1 + w, y1), (0, 255, 0), -1)
                cv2.putText(frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)

        occupancy, points_bev, _ = mapping(vehicle_centroids_original)
        top_view = draw_bev(occupancy, points_bev, h_slot_num, vehicle_class_ids)
        raw_frame = cv2.imencode('.jpg', frame)[1].tobytes()
        latest_frame = cv2.imencode('.jpg', top_view)[1].tobytes()
    if results[0].boxes is not None and results[0].boxes.id is not None:
        active_ids = set(results[0].boxes.id.cpu().numpy().astype(int))
    else:
        active_ids = set()

    for tid in list(track_slot_confirmed.keys()):
        if tid not in active_ids:
            mark_departed(tid, frame_ts)
            del track_slot_confirmed[tid]
            if tid in track_slot_dwell:
                del track_slot_dwell[tid]
        

@app.route('/')
def index():
    return render_template('index.html', rows=[])

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        if username in users and users[username]['password'] == password:
            user = User(username)
            login_user(user)
            return redirect(url_for('admin'))
        return 'Invalid credentials'
    return render_template('login.html')

@app.route('/logout')
@login_required
def logout():
    logout_user()
    return redirect(url_for('index'))

@app.route('/admin')
@login_required
def admin():
    rows = get_db()
    return render_template('admin.html', rows=rows)

@app.route('/video_feed')
def video_feed():
    return Response(
        generate_frames(),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )

@app.route('/raw_footage')
def raw_footage():
    return Response(
        generate_frames_raw(),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )
@app.route('/api/search')
def api_search():
    q = request.args.get('q', '')
    if len(q) < 2:  # Only search if user typed 2+ characters
        return jsonify([])
    results = search_plates(q)
    return jsonify(results)

def generate_frames():
    while True:
        global latest_frame
        if latest_frame is not None:
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + latest_frame + b'\r\n')
        time.sleep(0.1)

def generate_frames_raw():
    while True:
        global raw_frame
        if raw_frame is not None:
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + raw_frame + b'\r\n')
        time.sleep(0.1)

@app.route('/click_handler', methods=['POST'])
def handle_click():
    global h_slot_num
    data = request.get_json()
    x = data.get('x')
    y = data.get('y')
    _,_,slot=mapping([(x,y)],True)
    if slot is not None:
        h_slot_num = slot
        print(f"Clicked inside slot {slot}")
    else:
        h_slot_num = None
        print("Click not inside any parking spot")
    return jsonify({"status": "received", "x": x, "y": y})    

@app.route('/highlight_slot', methods=['POST'])
def highlight_slot():
    global h_slot_num
    data = request.get_json()
    slot_id = data.get('slot_id')
    
    if slot_id is None:
        return jsonify({'error': 'slot_id required'}), 400
    
    h_slot_num = slot_id
    return jsonify({'success': True, 'slot_id': slot_id})

@app.route('/get_slot_info')
def get_slot_info():
    global h_slot_num
    if h_slot_num is None:
        return jsonify([])
    rows = get_record(h_slot_num)
    return jsonify(rows)

@app.route('/generate_payment_qr', methods=['POST'])
def generate_payment_qr():
    data = request.get_json()
    plate_number     = data.get('plate_number', 'UNKNOWN')
    slot_id          = data.get('slot_id', 'N/A')
    duration_minutes = data.get('duration_minutes', 0)

    try:
        duration_minutes = float(duration_minutes) if duration_minutes else 0
    except (ValueError, TypeError):
        duration_minutes = 0

    amount = round(duration_minutes * PARKING_RATE_PER_MIN, 2)
    amount = max(amount, 10.0)  # Minimum charge NPR 10

    purchase_order_id = f"SLOT{slot_id}-{plate_number.replace(' ', '')}".upper()[:25]

    qr_string = generate_emvco_qr(
        amount_npr=amount,
        merchant_id=MERCHANT_ID,
        merchant_name=MERCHANT_NAME,
        city=CITY,
        purchase_order_id=purchase_order_id
    )
    qr_base64 = generate_qr_image(qr_string)

    return jsonify({
        "qr_base64": qr_base64,
        "amount": amount,
        "plate_number": plate_number,
        "slot_id": slot_id,
        "duration_minutes": round(duration_minutes, 2),
        "order_id": purchase_order_id
    })

if __name__ == '__main__':
    signal.signal(signal.SIGINT, signal_handler)
    # Start background processing thread
    thread = threading.Thread(target=start_processing, daemon=True)
    thread.start()

    # Run Flask app
    app.run(debug=False, threaded=True)