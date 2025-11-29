import sqlite3
from datetime import datetime

def log_entry(plate, position):
    conn = sqlite3.connect("data/db/parking.db")
    c = conn.cursor()
    c.execute("INSERT INTO logs (plate, entry_time, x, y) VALUES (?, ?, ?, ?)",
              (plate, datetime.now(), *position))
    conn.commit()
    conn.close()
