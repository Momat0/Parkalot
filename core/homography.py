import cv2
import numpy as np
from core.slot_detector import point_in_polygon
from utils.draw_utils import layout_base, drawspots, draw_vehicle_icons

spot_data = np.load('data/saved_spots.npz')
parking_spots = spot_data['spots'].tolist()
h_data = np.load('data/homography_data.npz')
M = h_data['H']


def mapping(test_points, highlight_mode=False, transform_anyway=False):
    contains = [False] * len(parking_spots)
    test_points = np.array(test_points, dtype=np.float32)
    if not highlight_mode:
        test_points = test_points.reshape(-1, 1, 2)
        if len(test_points) > 0:
            points_bev = cv2.perspectiveTransform(test_points, M)
            points_bev = points_bev.reshape(-1, 2)
        else:
            points_bev = np.array([])
    else:
        if transform_anyway:
            test_points = np.array(test_points, dtype=np.float32).reshape(-1, 1, 2)
            points_bev = cv2.perspectiveTransform(test_points, M).reshape(-1, 2)
        else:
            points_bev = test_points.reshape(-1, 2)

    last_containing = None
    for idx, spot in enumerate(parking_spots):
        for (cx_bev, cy_bev) in points_bev:
            if point_in_polygon((cx_bev, cy_bev), spot):
                contains[idx] = True
                last_containing = idx
                break
    return contains, points_bev, last_containing


def draw_bev(occupancy, points_bev, highlight, class_ids=None):  # <-- added class_ids
    top_view = layout_base.copy()
    top_view = drawspots(parking_spots, occupancy, top_view, highlight)

    if class_ids is None:
        class_ids = [2] * len(points_bev)  # fallback: treat all as cars

    # Draw PNG icons instead of dots
    top_view = draw_vehicle_icons(top_view, points_bev, class_ids, parking_spots)

    # Status text
    for idx, (spot, is_occupied) in enumerate(zip(parking_spots, occupancy)):
        status = "OCCUPIED" if is_occupied else "EMPTY"
        color = (0, 0, 255) if is_occupied else (0, 255, 0)
        text_pos = (int(spot[0][0]), int(spot[0][1]) - 10)
        cv2.putText(top_view, f"Spot {idx+1}: {status}", text_pos,
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    return top_view