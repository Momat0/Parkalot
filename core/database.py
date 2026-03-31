import sqlite3
import os
import datetime
import pandas

DB_PATH = "data/test.db"

def create_db():
    if not os.path.exists(DB_PATH):
        conn = sqlite3.connect(DB_PATH)
        conn.execute("""
            CREATE TABLE car_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                plate_number TEXT,
                track_id INTEGER UNIQUE,
                slot_id INTEGER,
                first_seen TIMESTAMP,
                last_seen TIMESTAMP,
                status TEXT DEFAULT 'parked'
            )
        """)
        conn.close()
    else:
        # Add status column to existing DB if it doesn't exist
        conn = sqlite3.connect(DB_PATH)
        try:
            conn.execute("ALTER TABLE car_logs ADD COLUMN status TEXT DEFAULT 'parked'")
            conn.commit()
        except sqlite3.OperationalError:
            pass  # Column already exists
        conn.close()
def _edit_distance(s1, s2):
    """Simple Levenshtein distance between two strings."""
    if s1 is None or s2 is None:
        return 999
    s1, s2 = s1.strip().upper(), s2.strip().upper()
    if len(s1) < len(s2):
        s1, s2 = s2, s1
    if len(s2) == 0:
        return len(s1)
    prev_row = range(len(s2) + 1)
    for i, c1 in enumerate(s1):
        curr_row = [i + 1]
        for j, c2 in enumerate(s2):
            curr_row.append(min(
                prev_row[j + 1] + 1,   # deletion
                curr_row[j] + 1,        # insertion
                prev_row[j] + (c1 != c2) # substitution
            ))
        prev_row = curr_row
    return prev_row[-1]

def _find_similar_parked(cursor, plate, slot_id, max_distance=3):
    """
    Check if a similar plate already exists as parked in the same slot.
    Returns (track_id, existing_plate) if found, else None.
    """
    if plate is None or plate.strip() == "" or "Recognizing" in plate:
        return None

    cursor.execute(
        "SELECT track_id, plate_number FROM car_logs WHERE slot_id = ? AND status = 'parked'",
        (slot_id,)
    )
    rows = cursor.fetchall()
    for row in rows:
        existing_plate = row[1]
        if existing_plate and _edit_distance(plate, existing_plate) <= max_distance:
            return (row[0], existing_plate)
    return None

def update_db(track_id, current_plate, slot):
    try:
        slot_int = int(slot) if slot is not None else 9999
    except (ValueError, TypeError):
        slot_int = 9999

    now = datetime.datetime.now()
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    # Check if this track_id already exists
    cursor.execute(
        "SELECT plate_number, slot_id FROM car_logs WHERE track_id = ?",
        (int(track_id),)
    )
    row = cursor.fetchone()

    if row:
        # Track already known — update as before
        cursor.execute(
            "UPDATE car_logs SET last_seen = ?, status = 'parked' WHERE track_id = ?",
            (now, int(track_id))
        )
        if current_plate and current_plate.strip() and (
            row[0] is None or row[0].strip() == "" or
            len(row[0].strip()) < 6 or "Recognizing" in row[0]
        ):
            cursor.execute(
                "UPDATE car_logs SET plate_number = ? WHERE track_id = ?",
                (current_plate.strip(), int(track_id))
            )
        if slot_int != 9999 and (row[1] == 9999 or row[1] is None):
            cursor.execute(
                "UPDATE car_logs SET slot_id = ? WHERE track_id = ?",
                (slot_int, int(track_id))
            )

    else:
        # New track_id — check if a similar plate is already parked in this slot
        similar = None
        if slot_int != 9999 and current_plate and "Recognizing" not in str(current_plate):
            similar = _find_similar_parked(cursor, current_plate, slot_int)

        if similar is not None:
            existing_track_id, existing_plate = similar
            # Merge — update the existing record with the new track_id's last_seen
            # and adopt the better (longer) plate reading
            better_plate = current_plate.strip() \
                if current_plate and len(current_plate.strip()) >= len(existing_plate.strip()) \
                else existing_plate

            cursor.execute("""
                UPDATE car_logs
                SET last_seen   = ?,
                    plate_number = ?,
                    status       = 'parked'
                WHERE track_id = ?
            """, (now, better_plate, existing_track_id))

            print(f"[DB] Merged track {track_id} into existing track "
                  f"{existing_track_id} ('{current_plate}' ~ '{existing_plate}') "
                  f"in slot {slot_int}")
        else:
            # Genuinely new vehicle — insert fresh record
            plate_to_store = current_plate.strip() \
                if current_plate and current_plate.strip() else None
            cursor.execute("""
                INSERT INTO car_logs
                    (plate_number, track_id, first_seen, last_seen, slot_id, status)
                VALUES (?, ?, ?, ?, ?, 'parked')
            """, (plate_to_store, int(track_id), now, now, slot_int))

    conn.commit()
    conn.close()


def mark_departed(track_id):
    """Mark a vehicle as departed when it leaves its slot."""
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        "UPDATE car_logs SET status = 'departed', last_seen = ? WHERE track_id = ?",
        (datetime.datetime.now(), int(track_id))
    )
    conn.commit()
    conn.close()


def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    rows = conn.execute("SELECT * FROM car_logs").fetchall()
    conn.close()
    return rows


def get_record(slot):
    try:
        slot_int = int(slot)
    except (ValueError, TypeError):
        return []
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    # Only show currently parked vehicles for a slot
    rows = conn.execute(
        "SELECT * FROM car_logs WHERE slot_id = ? AND status = 'parked'",
        (slot_int,)
    ).fetchall()
    conn.close()
    result = []
    for row in rows:
        row_dict = dict(row)
        try:
            first = datetime.datetime.strptime(row_dict['first_seen'], '%Y-%m-%d %H:%M:%S.%f')
            last  = datetime.datetime.strptime(row_dict['last_seen'],  '%Y-%m-%d %H:%M:%S.%f')
            row_dict['duration_minutes'] = round((last - first).total_seconds() / 60, 2)
        except (TypeError, ValueError, KeyError):
            row_dict['duration_minutes'] = None
        result.append(row_dict)
    return result


def db_cleanup():
    print("Dumping database to CSV")
    if os.path.exists(DB_PATH):
        conn = sqlite3.connect(DB_PATH)
        df = pandas.read_sql_query("select * from car_logs", conn)
        conn.close()
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        csv_path = f"vehicle_logs/{timestamp}.csv"
        df.to_csv(csv_path, index=False)
        try:
            os.remove(DB_PATH)
            print(f"File '{DB_PATH}' has been deleted.")
        except PermissionError:
            print(f"Permission denied: could not delete '{DB_PATH}'.")
        except Exception as e:
            print(f"An error occurred: {e}")


def search_plates(query):
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    fuzzy_query = '%' + '%'.join(list(query)) + '%'
    sql = "SELECT * FROM car_logs WHERE plate_number LIKE ? ORDER BY last_seen DESC LIMIT 10"
    rows = conn.execute(sql, (fuzzy_query,)).fetchall()
    conn.close()
    result = []
    for row in rows:
        row_dict = dict(row)
        try:
            first = datetime.datetime.strptime(row_dict['first_seen'], '%Y-%m-%d %H:%M:%S.%f')
            last  = datetime.datetime.strptime(row_dict['last_seen'],  '%Y-%m-%d %H:%M:%S.%f')
            row_dict['duration_minutes'] = round((last - first).total_seconds() / 60, 2)
        except:
            row_dict['duration_minutes'] = 0
        result.append(row_dict)
    return result