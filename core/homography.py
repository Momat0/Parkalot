import cv2
import numpy as np
from core.slot_detector import point_in_polygon
from utils.draw_utils import layout_base, drawspots

vehicle_centroids_original = []
track_ids_list = []

spot_data=np.load('data/saved_spots.npz')
parking_spots=spot_data['spots'].tolist()
h_data=np.load('data/homography_data.npz')
M=h_data['H']

def mapping():
    # Convert centroids to BEV coordinates
    occupancy = [False] * len(parking_spots)
    points_original = np.array(vehicle_centroids_original, dtype=np.float32).reshape(-1, 1, 2)
    if len(points_original) > 0:
        points_bev = cv2.perspectiveTransform(points_original, M)
        points_bev = points_bev.reshape(-1, 2)  # (N, 2)
    else:
        points_bev = np.array([])

    # Check occupancy per slot
    for idx, spot in enumerate(parking_spots):
        for (cx_bev, cy_bev) in points_bev:
            if point_in_polygon((cx_bev, cy_bev), spot):
                occupancy[idx] = True
                break
    return occupancy, points_bev

def draw_bev(occupancy,points_bev,hightlight):
    # Create BEV canvas
    top_view = layout_base.copy()
    top_view=drawspots(parking_spots, occupancy, top_view, hightlight)

    # Optionally: draw vehicle positions in BEV
    for (cx_bev, cy_bev) in points_bev:
        cv2.circle(top_view, (int(cx_bev), int(cy_bev)), 5, (0, 255, 255), -1)

    # Also draw status text
    for idx, (spot, is_occupied) in enumerate(zip(parking_spots, occupancy)):
        status = "OCCUPIED" if is_occupied else "EMPTY"
        color = (0, 0, 255) if is_occupied else (0, 255, 0)
        text_pos = (int(spot[0][0]), int(spot[0][1]) - 10)
        cv2.putText(top_view, f"Spot {idx+1}: {status}", text_pos,
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    return top_view