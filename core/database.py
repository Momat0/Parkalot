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
                status TEXT DEFAULT 'parked',
                votes TEXT DEFAULT '{}'
            )
        """)
        conn.close()
    else:
        conn = sqlite3.connect(DB_PATH)
        for col, default in [('status', "'parked'"), ('votes', "'{}'")]:
            try:
                conn.execute(f"ALTER TABLE car_logs ADD COLUMN {col} TEXT DEFAULT {default}")
                conn.commit()
            except sqlite3.OperationalError:
                pass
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

def update_db(track_id, current_plate, slot,timestamp=None):
    try:
        slot_int = int(slot) if slot is not None else 9999
    except (ValueError, TypeError):
        slot_int = 9999

    now = timestamp if timestamp is not None else datetime.datetime.now()
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    # Check if this track_id already exists
    cursor.execute(
        "SELECT plate_number, slot_id FROM car_logs WHERE track_id = ?",
        (int(track_id),)
    )
    row = cursor.fetchone()

    if row:
        import json
        cursor.execute(
            "UPDATE car_logs SET last_seen = ?, status = 'parked' WHERE track_id = ?",
            (now, int(track_id))
        )
        # Update vote tally for existing track
        cursor.execute("SELECT votes FROM car_logs WHERE track_id = ?", (int(track_id),))
        votes_raw = cursor.fetchone()
        try:
            votes = json.loads(votes_raw[0]) if votes_raw and votes_raw[0] else {}
        except (TypeError, ValueError):
            votes = {}

        if current_plate and current_plate.strip() and "Recognizing" not in str(current_plate) and len(current_plate.replace(" ", "")) >= 7:
            votes[current_plate.strip()] = votes.get(current_plate.strip(), 0) + 1
            best_plate = max(votes, key=votes.get)
            cursor.execute(
                "UPDATE car_logs SET plate_number = ?, votes = ? WHERE track_id = ?",
                (best_plate, json.dumps(votes), int(track_id))
            )

        if slot_int != 9999 and (row[1] == 9999 or row[1] is None):
            cursor.execute(
                "UPDATE car_logs SET slot_id = ? WHERE track_id = ?",
                (slot_int, int(track_id))
            )

    else:
        # New track_id — check if ANY parked record already exists in this slot
        if slot_int != 9999:
            cursor.execute(
                "SELECT track_id, plate_number, votes FROM car_logs WHERE slot_id = ? AND status = 'parked'",
                (slot_int,)
            )
            existing = cursor.fetchone()

            if existing is not None:
                existing_track_id  = existing[0]
                existing_plate     = existing[1]
                existing_votes_raw = existing[2]

                # Deserialize vote counts
                try:
                    import json
                    existing_votes = json.loads(existing_votes_raw) if existing_votes_raw else {}
                except (TypeError, ValueError):
                    existing_votes = {}

                # Add current plate reading to vote tally
                if current_plate and current_plate.strip() and "Recognizing" not in str(current_plate) and len(current_plate.replace(" ", "")) >= 7:
                    existing_votes[current_plate.strip()] = existing_votes.get(current_plate.strip(), 0) + 1

                # Pick most voted plate
                best_plate = max(existing_votes, key=existing_votes.get) if existing_votes else existing_plate

                cursor.execute("""
                    UPDATE car_logs
                    SET last_seen    = ?,
                        plate_number = ?,
                        votes        = ?,
                        status       = 'parked'
                    WHERE track_id = ?
                """, (now, best_plate, json.dumps(existing_votes), existing_track_id))

                print(f"[DB] Slot {slot_int} already occupied — merged track {track_id} "
                      f"into track {existing_track_id}, plate votes: {existing_votes}, best: {best_plate}")

            else:
                # No existing parked record in this slot — fresh insert
                import json
                initial_votes = {}
                if current_plate and current_plate.strip() and "Recognizing" not in str(current_plate) and len(current_plate.replace(" ", "")) >= 7:
                    initial_votes[current_plate.strip()] = 1

                plate_to_store = current_plate.strip() if current_plate and current_plate.strip() and len(current_plate.replace(" ", "")) >= 7 else None
                cursor.execute("""
                    INSERT INTO car_logs
                        (plate_number, track_id, first_seen, last_seen, slot_id, status, votes)
                    VALUES (?, ?, ?, ?, ?, 'parked', ?)
                """, (plate_to_store, int(track_id), now, now, slot_int, json.dumps(initial_votes)))
        else:
            # slot unknown — insert as before
            plate_to_store = current_plate.strip() if current_plate and current_plate.strip() and len(current_plate.replace(" ", "")) >= 7 else None
            cursor.execute("""
                INSERT INTO car_logs
                    (plate_number, track_id, first_seen, last_seen, slot_id, status, votes)
                VALUES (?, ?, ?, ?, ?, 'parked', '{}')
            """, (plate_to_store, int(track_id), now, now, slot_int))

    conn.commit()
    conn.close()


def mark_departed(track_id,timestamp=None):
    """Mark a vehicle as departed when it leaves its slot."""
    now = timestamp if timestamp is not None else datetime.datetime.now()
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        "UPDATE car_logs SET status = 'departed', last_seen = ? WHERE track_id = ?",
        (now, int(track_id))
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