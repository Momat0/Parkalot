import cv2
import numpy as np
import os

LAYOUT_W, LAYOUT_H = 500, 600
layout_base = np.ones((LAYOUT_H, LAYOUT_W, 3), dtype=np.uint8) * 255

# Map COCO class IDs to PNG files
VEHICLE_ICON_PATHS = {
    2: "static/car.png",
    3: "static/bike.png",
    5: "static/bus.png",
    7: "static/truck.png",
}

# Preload and cache icons (with alpha channel)
_icon_cache = {}

def _load_icon(class_id):
    if class_id in _icon_cache:
        return _icon_cache[class_id]
    path = VEHICLE_ICON_PATHS.get(class_id, "static/vehicle.png")
    icon = cv2.imread(path, cv2.IMREAD_UNCHANGED)  # load with alpha if present
    if icon is None:
        icon = cv2.imread("static/vehicle.png", cv2.IMREAD_UNCHANGED)
    _icon_cache[class_id] = icon
    return icon


def _get_slot_size(spot):
    """Estimate the bounding box width and height of a parking slot polygon."""
    pts = np.array(spot)
    x_min, y_min = pts.min(axis=0)
    x_max, y_max = pts.max(axis=0)
    w = max(int(x_max - x_min), 10)
    h = max(int(y_max - y_min), 10)
    return w, h


def _overlay_icon(canvas, icon, cx, cy, width, height):
    """Overlay icon (with or without alpha) centred at (cx, cy), scaled to (width, height)."""
    icon_resized = cv2.resize(icon, (width, height), interpolation=cv2.INTER_AREA)

    x1 = cx - width // 2
    y1 = cy - height // 2
    x2 = x1 + width
    y2 = y1 + height

    # Clamp to canvas bounds
    cx1 = max(x1, 0)
    cy1 = max(y1, 0)
    cx2 = min(x2, canvas.shape[1])
    cy2 = min(y2, canvas.shape[0])

    # Corresponding region in the resized icon
    ix1 = cx1 - x1
    iy1 = cy1 - y1
    ix2 = ix1 + (cx2 - cx1)
    iy2 = iy1 + (cy2 - cy1)

    if cx2 <= cx1 or cy2 <= cy1:
        return  # completely out of frame

    roi = canvas[cy1:cy2, cx1:cx2]
    icon_crop = icon_resized[iy1:iy2, ix1:ix2]

    if icon_resized.shape[2] == 4:  # has alpha channel
        alpha = icon_crop[:, :, 3:4] / 255.0
        icon_bgr = icon_crop[:, :, :3]
        canvas[cy1:cy2, cx1:cx2] = (icon_bgr * alpha + roi * (1 - alpha)).astype(np.uint8)
    else:
        canvas[cy1:cy2, cx1:cx2] = icon_crop


def drawspots(parking_spots, occupancy, top_view, highlight_slot=None):
    for idx, spot in enumerate(parking_spots):
        if highlight_slot is not None and idx == highlight_slot:
            color = (0, 255, 255)
            thickness = 4
        else:
            color = (0, 0, 255) if occupancy[idx] else (0, 255, 0)
            thickness = 2

        cv2.polylines(top_view, [np.array(spot, np.int32)], True, color, thickness)
        status = "OCCUPIED" if occupancy[idx] else "EMPTY"
        cv2.putText(
            top_view, f"Spot {idx+1}: {status}",
            (int(spot[0][0]), int(spot[0][1] - 10)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1
        )
    return top_view


def draw_vehicle_icons(top_view, points_bev, class_ids, parking_spots):
    """
    Draw vehicle PNG icons on the BEV canvas.
    - points_bev: list/array of (cx, cy) in BEV space
    - class_ids:  list of COCO class IDs parallel to points_bev
    - parking_spots: used to determine icon size per slot
    """
    from core.slot_detector import point_in_polygon  # avoid circular import

    for (cx_bev, cy_bev), class_id in zip(points_bev, class_ids):
        icon = _load_icon(class_id)
        if icon is None:
            # Fallback: draw a dot
            cv2.circle(top_view, (int(cx_bev), int(cy_bev)), 5, (0, 255, 255), -1)
            continue

        # Find which slot this vehicle is in to get the icon size
        slot_w, slot_h = 40, 40  # default fallback size
        # for spot in parking_spots:
        #     if point_in_polygon((cx_bev, cy_bev), spot):
        #         slot_w, slot_h = _get_slot_size(spot)
        #         break

        _overlay_icon(top_view, icon, int(cx_bev), int(cy_bev), slot_w, slot_h)

    return top_view