import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image
import os
import cv2
import numpy as np

# ---------- CONFIG ----------
MODEL_PATH = "models/ocr/classify_plate.pth"
IMG_SIZE = (100, 50)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------- MODEL ARCHITECTURE ----------
class SimpleCNN(nn.Module):
    def __init__(self, num_classes, img_size=(100, 50)):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        with torch.no_grad():
            dummy = torch.zeros(1, 1, *img_size)
            n_features = self.features(dummy).numel()

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(n_features, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        return self.classifier(self.features(x))


# ---------- TRANSFORMS ----------
inference_tf = transforms.Compose([
    transforms.Resize(IMG_SIZE),
    transforms.Grayscale(1),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])


# ---------- GLOBAL MODEL HOLDER ----------
_model = None
_class_names = None


def load_model_once(model_path=MODEL_PATH):
    """Load model once and cache it globally."""
    global _model, _class_names
    if _model is not None:
        return _model, _class_names

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file '{model_path}' not found!")

    checkpoint = torch.load(model_path, map_location=DEVICE)
    _class_names = checkpoint.get("class_names", ["Class 0", "Class 1"])
    num_classes = len(_class_names)

    _model = SimpleCNN(num_classes).to(DEVICE)
    _model.load_state_dict(checkpoint["model_state"])
    _model.eval()
    return _model, _class_names


def predict_from_cv2_image(cv2_img):
    """
    Predict embossed vs non-embossed from an OpenCV image (BGR or grayscale).
    
    Args:
        cv2_img (np.ndarray): Input image from cv2.imread() or similar.
    
    Returns:
        int: class index (0 = not embossed, 1 = embossed)
    """
    if cv2_img is None:
        raise ValueError("Input image is None")

    # Handle grayscale or BGR
    if cv2_img.ndim == 2:
        # Grayscale: convert to RGB by stacking
        rgb = cv2.cvtColor(cv2_img, cv2.COLOR_GRAY2RGB)
    elif cv2_img.ndim == 3:
        if cv2_img.shape[2] == 3:
            rgb = cv2.cvtColor(cv2_img, cv2.COLOR_BGR2RGB)
        elif cv2_img.shape[2] == 1:
            rgb = cv2.cvtColor(cv2_img, cv2.COLOR_GRAY2RGB)
        else:
            raise ValueError("Unsupported number of channels in input image")
    else:
        raise ValueError("Invalid image shape")

    # Convert to PIL for compatibility with torchvision transforms
    pil_img = Image.fromarray(rgb)

    # Preprocess
    tensor = inference_tf(pil_img).unsqueeze(0).to(DEVICE)

    # Load model (cached after first call)
    model, class_names = load_model_once()

    # Inference
    with torch.no_grad():
        outputs = model(tensor)
        probs = torch.softmax(outputs, dim=1)[0]
        class_idx = torch.argmax(probs).item()

    return class_idx


# ---------- OPTIONAL: Keep CLI functionality ----------
def _predict_from_path(image_path):
    """Internal helper for CLI (not needed for import use)."""
    model, class_names = load_model_once()
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image '{image_path}' not found")
    img = Image.open(image_path).convert("RGB")
    tensor = inference_tf(img).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        out = model(tensor)
        idx = torch.argmax(torch.softmax(out, dim=1)[0]).item()
    return idx, class_names[idx], torch.softmax(out, dim=1)[0][idx].item()


def display_result(image_path, class_name, confidence, class_idx):
    print("=" * 60)
    print(f"Image: {image_path}")
    print("=" * 60)
    status = "EMBOSSED ✓" if class_idx == 1 else "NOT EMBOSSED ❌"
    print(f"Prediction: {status}")
    print(f"Class: {class_name}")
    print(f"Confidence: {confidence:.4f} ({confidence*100:.2f}%)")
    print("=" * 60 + "\n")


def main():
    import sys
    if len(sys.argv) < 2:
        image_path = input("Enter image path: ").strip()
    else:
        image_path = sys.argv[1]

    try:
        model, class_names = load_model_once()
        img_pil = Image.open(image_path).convert("RGB")
        tensor = inference_tf(img_pil).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            out = model(tensor)
            probs = torch.softmax(out, dim=1)[0]
            class_idx = probs.argmax().item()
            conf = probs[class_idx].item()
        display_result(image_path, class_names[class_idx], conf, class_idx)
    except Exception as e:
        print(f"Error: {e}")


if __name__ == "__main__":
    main()
