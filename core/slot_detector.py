import cv2
import numpy as np

def point_in_polygon(point, polygon):
    poly = np.array(polygon, dtype=np.int32).reshape(-1, 1, 2)
    dist = cv2.pointPolygonTest(poly, point, measureDist=False)
    return dist >= 0  # True if inside or on boundary
