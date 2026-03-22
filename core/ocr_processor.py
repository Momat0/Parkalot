import numpy as np
import cv2
from core.detector import Character

detectChar = Character()

def preprocess(plate_img):
    resized = cv2.resize(plate_img, (480, 480), interpolation=cv2.INTER_LINEAR)
    grayscaled = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    # Enhance contrast using CLAHE
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(grayscaled)
    return enhanced

def ocr(plate_img):
    processed_frame = preprocess(plate_img)

    if len(processed_frame.shape) == 2:
        processed_frame = cv2.cvtColor(processed_frame, cv2.COLOR_GRAY2RGB)
    elif processed_frame.shape[2] == 1:
        processed_frame = cv2.cvtColor(processed_frame, cv2.COLOR_GRAY2RGB)
    
    results = detectChar.detect(processed_frame)

    detections = []
    for result in results:
        for box in result.boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            xc = (x1 + x2) / 2
            yc = (y1 + y2) / 2
            cls = int(box.cls.cpu().numpy()[0])
            char = result.names[cls]
            detections.append((xc, yc, char))

    if not detections:
        print("No characters detected.")
        return ""

    detections = np.array(detections, dtype=object)
    x_coords = detections[:, 0].astype(float)
    y_coords = detections[:, 1].astype(float)
    chars = detections[:, 2]

    # 🚀 STEP 1: Estimate Skew Angle using PCA
    # We need to find the dominant direction of the text to correct sorting
    points = np.vstack((x_coords, y_coords)).T
    angle = 0
    
    if len(points) > 1:
        # Center the points
        mean = np.mean(points, axis=0)
        centered = points - mean
        
        # Covariance matrix
        cov = np.cov(centered, rowvar=False)
        
        # Eigenvectors and values
        eig_vals, eig_vecs = np.linalg.eig(cov)
        
        # The eigenvector corresponding to the largest eigenvalue is the main axis
        primary_axis = eig_vecs[:, np.argmax(eig_vals)]
        
        # Calculate angle of the primary axis
        angle = np.arctan2(primary_axis[1], primary_axis[0])
        
        # 🚀 STEP 2: Rotate Coordinates to align text horizontally
        # We rotate by -angle to make the text flat
        cos_a = np.cos(-angle)
        sin_a = np.sin(-angle)
        
        # Apply rotation matrix to all points
        # x' = x*cos - y*sin
        # y' = x*sin + y*cos
        x_coords_rotated = x_coords * cos_a - y_coords * sin_a
        y_coords_rotated = x_coords * sin_a + y_coords * cos_a
    else:
        # If only 1 character, no rotation needed
        x_coords_rotated = x_coords
        y_coords_rotated = y_coords

    # 🚀 STEP 3: Use Rotated Coordinates for Clustering and Sorting
    # The logic remains the same, but now 'y' represents vertical distance 
    # relative to the text baseline, not the image frame.
    def cluster_rows(y_c, threshold=15):
        sorted_indices = np.argsort(y_c)
        rows = []
        current_row = []
        for i in sorted_indices:
            if not current_row or (y_c[i] - y_c[current_row[-1]]) < threshold:
                current_row.append(i)
            else:
                rows.append(current_row)
                current_row = [i]
        if current_row:
            rows.append(current_row)
        return rows

    # Use ROTATED y for row clustering
    row_groups = cluster_rows(y_coords_rotated)

    plate_parts = []
    for row_indices in row_groups:
        # Use ROTATED x for left-to-right sorting within the row
        row_dets = [(x_coords_rotated[i], chars[i]) for i in row_indices]
        row_dets.sort(key=lambda x: x[0]) 
        row_text = ''.join([char for _, char in row_dets])
        plate_parts.append(row_text)

    plate_number = ' '.join(plate_parts)
    return plate_number