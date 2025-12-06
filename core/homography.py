import cv2
import numpy as np

# def get_homography_matrix():
#     src_points = np.array([[50,300], [300,280], [400,400], [20,400]], dtype=np.float32)
#     dst_points = np.array([[0,0], [10,0], [10,5], [0,5]], dtype=np.float32)
#     H, _ = cv2.findHomography(src_points, dst_points)
#     return H

def image_to_world(x, y, H):
    point = np.array([[[x, y]]], dtype=np.float32)
    transformed = cv2.perspectiveTransform(point, H)
    return transformed[0][0]
