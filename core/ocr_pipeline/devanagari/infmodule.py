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

def rotate_image(image, angle):
    """Rotate image clockwise by given angle (negative = clockwise)"""
    image_center = tuple(np.array(image.shape[1::-1]) / 2.0)
    rot_mat = cv2.getRotationMatrix2D(image_center, -angle, 1.0)  # Negative for clockwise
    result = cv2.warpAffine(image, rot_mat, image.shape[1::-1], flags=cv2.INTER_LINEAR)
    return result

def count_lines_from_detections(detections, y_threshold=20):
    """Count how many text lines are detected based on Y-coordinate gaps"""
    if not detections:
        return 0
    
    y_coords = sorted([d[1] for d in detections])
    lines = 1
    for i in range(1, len(y_coords)):
        if y_coords[i] - y_coords[i-1] > y_threshold:
            lines += 1
    return lines

def sort_detections(detections):
    """Sort detections into rows and build plate number string"""
    if not detections:
        return ""
    
    detections = np.array(detections, dtype=object)
    x_coords = detections[:, 0].astype(float)
    y_coords = detections[:, 1].astype(float)
    chars = detections[:, 2]
    
    def cluster_rows(y_c, threshold=20):
        sorted_indices = np.argsort(y_c)
        rows = []
        current_row = [sorted_indices[0]]
        for i in sorted_indices[1:]:
            if y_c[i] - y_c[current_row[-1]] < threshold:
                current_row.append(i)
            else:
                rows.append(current_row)
                current_row = [i]
        rows.append(current_row)
        return rows
    
    row_groups = cluster_rows(y_coords)
    
    plate_parts = []
    for row_indices in row_groups:
        row_dets = [(x_coords[i], chars[i]) for i in row_indices]
        row_dets.sort(key=lambda x: x[0])  # Sort left to right
        row_text = ''.join(char for _, char in row_dets)
        plate_parts.append(row_text)
    
    plate_number = ' '.join(plate_parts)
    return plate_number

def ocr_single_attempt(plate_img):
    """Fallback OCR without rotation search"""
    processed_frame = preprocess(plate_img)
    
    if len(processed_frame.shape) == 2:
        processed_frame = cv2.cvtColor(processed_frame, cv2.COLOR_GRAY2RGB)
    elif len(processed_frame.shape) == 1:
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
        return ""
    
    return sort_detections(detections)

def ocr(plate_img, debug=False):
    """
    OCR with iterative rotation search.
    Tries multiple angles and picks the result with valid line count (1-3 lines for Nepali plates).
    """
    
    best_result = None
    best_line_count = 999
    best_angle = 0
    best_detections = None
    
    # Rotation angles to try (coarse search for severely skewed plates)
    # Negative = clockwise rotation
    rotation_angles = [0, -10, -15, -20, -25, -30, -35, -40, 10, 15, 20]
    
    for angle in rotation_angles:
        # Rotate image if needed
        if angle == 0:
            test_img = plate_img.copy()
        else:
            test_img = rotate_image(plate_img, angle)
        
        # Preprocess
        processed_frame = preprocess(test_img)
        
        if len(processed_frame.shape) == 2:
            processed_frame = cv2.cvtColor(processed_frame, cv2.COLOR_GRAY2RGB)
        elif len(processed_frame.shape) == 3 and processed_frame.shape[2] == 1:
            processed_frame = cv2.cvtColor(processed_frame, cv2.COLOR_GRAY2RGB)
        
        # Detect characters
        results = detectChar.detect(processed_frame)
        
        # Extract detections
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
            if debug:
                print(f"Angle {angle}°: No detections")
            continue
        
        # Count lines
        line_count = count_lines_from_detections(detections, y_threshold=20)
        
        if debug:
            print(f"Angle {angle}°: {len(detections)} chars, {line_count} lines")
        
        # ✅ If line count is valid (1-3 for Nepali plates), this is likely correct rotation
        if 1 <= line_count <= 3:
            # Prefer results with fewer lines (more compact = less skew)
            if line_count < best_line_count:
                best_result = sort_detections(detections)
                best_line_count = line_count
                best_angle = angle
                best_detections = detections
            
            # If we get 1-2 lines, that's ideal - can stop early
            if line_count <= 2:
                if debug:
                    print(f"✓ Found optimal result at {angle}°")
                break
        else:
            if debug:
                print(f"Angle {angle}°: Invalid line count ({line_count}), skipping")
    
    # If no valid result found, return fallback
    if best_result is None:
        if debug:
            print(f"⚠ Warning: Could not find valid plate structure. Tried {len(rotation_angles)} rotations.")
        return ocr_single_attempt(plate_img)
    
    if debug:
        print(f"✓ OCR successful at {best_angle}° rotation, {best_line_count} line(s) detected")
        print(f"  Result: {best_result}")
    
    return best_result