import numpy as np
import cv2
from core.detector import Character

detectChar = Character()

path = r"static\nepal2013.jpg"
plate_img =cv2.imread(path)

def preprocess(plate_img):
    resized = cv2.resize(plate_img, (640, 640))
    grayscaled = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    # Enhance contrast using CLAHE
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(grayscaled)

    # Binarization using adaptive thresholding
    binary = cv2.adaptiveThreshold(enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                    cv2.THRESH_BINARY, 11, 2)
    return enhanced

processed_frame = preprocess(plate_img)

if len(processed_frame.shape) == 2:      # grayscale H×W
    processed_frame = cv2.cvtColor(processed_frame, cv2.COLOR_GRAY2RGB)
elif processed_frame.shape[2] == 1:      # H×W×1
    processed_frame = cv2.cvtColor(processed_frame, cv2.COLOR_GRAY2RGB)

cv2.imshow("Processed Plate", processed_frame)
cv2.waitKey(0)
cv2.destroyAllWindows() 
results = detectChar.detect(processed_frame)

detections = []
for result in results:
    for box in result.boxes:
        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
        xc = (x1 + x2) / 2  # Center x
        yc = (y1 + y2) / 2  # Center y
        cls = int(box.cls.cpu().numpy()[0])
        char = result.names[cls]
        detections.append((xc, yc, char))

if not detections:
    print("No characters detected.")
else:
    detections = np.array(detections, dtype=object)
    x_coords = detections[:, 0].astype(float)
    y_coords = detections[:, 1].astype(float)
    chars = detections[:, 2]

    # 🚀 Cluster by rows using k-means or simple thresholding
    # Using threshold-based clustering for simplicity
    def cluster_rows(y_coords, threshold=15):  # Adjust threshold based on image scale
        sorted_indices = np.argsort(y_coords)
        rows = []
        current_row = []
        for i in sorted_indices:
            if not current_row or (y_coords[i] - y_coords[current_row[-1]]) < threshold:
                current_row.append(i)
            else:
                rows.append(current_row)
                current_row = [i]
        if current_row:
            rows.append(current_row)
        return rows

    row_groups = cluster_rows(y_coords)

    # Build plate number row by row
    plate_parts = []
    for row_indices in row_groups:
        row_dets = [(x_coords[i], chars[i]) for i in row_indices]
        row_dets.sort(key=lambda x: x[0])  # Sort left to right
        row_text = ''.join([char for _, char in row_dets])
        plate_parts.append(row_text)

    # Combine rows (top to bottom)
    plate_number = ' '.join(plate_parts)  # Use space or newline as separator
    print("Detected Plate Number:", plate_number)