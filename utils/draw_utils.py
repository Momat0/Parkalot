import cv2
import numpy as np

LAYOUT_W, LAYOUT_H = 500, 600
layout_base = np.ones((LAYOUT_H, LAYOUT_W, 3), dtype=np.uint8) * 255  # white background

def drawspots(parking_spots,occupancy,top_view,highlist_slot=None):
    # Draw slot labels and borders with color
    for idx, spot in enumerate(parking_spots):
        if highlist_slot is not None and idx==highlist_slot:
            color = (0, 255, 255) #yellow for highlighted slots
            thickness = 4
        else:
            color = (0, 0, 255) if occupancy[idx] else (0, 255, 0)  # red = occupied and green = empty
            thickness = 2

        cv2.polylines(top_view, [np.array(spot, np.int32)], True, color, thickness)
        status = "OCCUPIED" if occupancy[idx] else "EMPTY"
        cv2.putText(
            top_view, f"Spot {idx+1}: {status}",
            (int(spot[0][0]), int(spot[0][1] - 10)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1
        )

    return top_view
    