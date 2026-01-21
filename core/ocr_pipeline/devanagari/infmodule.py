import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from ultralytics import YOLO

# ================= CONFIG =================
Y_LINE_THRESHOLD = 15
IMG_SIZE = (32, 32)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
checkpoint = torch.load("models/ocr/char_classifier.pth", map_location=device)
# IMPORTANT: must match training folder order
CLASS_NAMES =  checkpoint['class_names']



# ================= CNN MODEL =================
class SimpleCNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 8 * 8, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        return self.classifier(self.features(x))

# Load CNN
cnn_model = SimpleCNN(len(CLASS_NAMES)).to(device)
cnn_model.load_state_dict(checkpoint['model_state'])
cnn_model.eval()

# ================= YOLO DETECTOR =================
char_detector = YOLO("models/ocr/yolo11s-charin-plateno-detect.pt")

# ================= TRANSFORM =================
transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Grayscale(),
    transforms.Resize(IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

# ================= SORTING =================
def sort_by_line_and_x(boxes):
    boxes.sort(key=lambda b: b[1])
    lines, current = [], []

    for b in boxes:
        if not current:
            current.append(b)
            continue

        avg_y = np.mean([(x[1] + x[3]) / 2 for x in current])
        cur_y = (b[1] + b[3]) / 2

        if abs(cur_y - avg_y) < Y_LINE_THRESHOLD:
            current.append(b)
        else:
            lines.append(current)
            current = [b]

    if current:
        lines.append(current)

    result = []
    for line in lines:
        line.sort(key=lambda b: b[0])
        result.extend(line)

    return result

# ================= RECOGNITION =================
def recognize_plate(img):
    if img is None:
        return "", None

    det = char_detector.predict(img, conf=0.4, iou=0.5, verbose=False)
    boxes = []

    for b in det[0].boxes:
        x1, y1, x2, y2 = map(int, b.xyxy[0])
        crop = img[y1:y2, x1:x2]
        if crop.size > 0:
            boxes.append((x1, y1, x2, y2, crop))

    boxes = sort_by_line_and_x(boxes)

    plate_text = ""

    for x1, y1, x2, y2, crop in boxes:
        input_tensor = transform(crop).unsqueeze(0).to(device)

        with torch.no_grad():
            logits = cnn_model(input_tensor)
            cls_id = logits.argmax(dim=1).item()
            char = CLASS_NAMES[cls_id]

        plate_text += char

    return plate_text
