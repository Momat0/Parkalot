import cv2
import numpy as np
from ultralytics import YOLO

#Step 3

def point_in_polygon(point, poly):
    """Ray-casting algorithm"""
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
                        xinters = (y - py1) * (px2 - px1) / (py2 - py1 + 1e-5) + px1
                    if px1 == px2 or x <= xinters:
                        inside = not inside
        px1, py1 = px2, py2

    return inside
