# plate_classifier.py - Modular Inference Module (OpenCV Support)
import os
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
from pathlib import Path
from typing import Union, List, Dict, Tuple, Optional

# ========== CONFIG ==========
DEFAULT_MODEL_PATH = "models/ocr/classify_plate.pth"
DEFAULT_IMG_SIZE = (50, 100)  # (height, width)
DEFAULT_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ========== MODEL DEFINITION ==========
class SimpleCNN(nn.Module):
    """Simple CNN for plate classification"""
    def __init__(self, num_classes=2, input_size=(50, 100)):
        super().__init__()
        self.input_size = input_size
        
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.1),
            
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.1),
            
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.1),
            
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.1),
        )
        
        self._set_classifier(input_size, num_classes)
    
    def _set_classifier(self, input_size, num_classes):
        img_height, img_width = input_size
        dummy = torch.zeros(1, 3, img_height, img_width)
        with torch.no_grad():
            features = self.features(dummy)
        _, channels, h, w = features.shape
        flat_size = channels * h * w
        
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat_size, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )
    
    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


# ========== INFERENCE ENGINE ==========
class PlateClassifier:
    """
    Modular plate classifier for inference.
    Supports: file paths, PIL Images, OpenCV (cv2) images, numpy arrays
    
    Usage:
        classifier = PlateClassifier()
        result = classifier.predict("image.jpg")
        # OR
        img = cv2.imread("image.jpg")
        result = classifier.predict(img)
    """
    
    def __init__(
        self,
        model_path: str = DEFAULT_MODEL_PATH,
        device: str = DEFAULT_DEVICE,
        img_size: Tuple[int, int] = DEFAULT_IMG_SIZE
    ):
        """
        Initialize the classifier.
        
        Args:
            model_path: Path to trained model checkpoint
            device: Device to use ('cuda' or 'cpu')
            img_size: Input image size (height, width)
        """
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.img_size = img_size
        self.model = self._load_model(model_path)
        self.transform = self._get_transforms()
        
        print(f"✅ PlateClassifier initialized")
        print(f"   Model: {model_path}")
        print(f"   Device: {self.device}")
        print(f"   Image Size: {img_size[1]}x{img_size[0]} (WxH)")
    
    def _load_model(self, model_path: str) -> nn.Module:
        """Load model from checkpoint"""
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model not found: {model_path}")
        
        checkpoint = torch.load(model_path, map_location=self.device)
        
        # Get config from checkpoint
        input_size = checkpoint.get('input_size', self.img_size)
        class_names = checkpoint.get('class_names', ['embossed', 'devanagari'])
        num_classes = len(class_names)
        
        # Create and load model
        model = SimpleCNN(num_classes=num_classes, input_size=input_size)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(self.device)
        model.eval()
        
        # Store class mapping
        self.class_names = class_names
        self.idx_to_class = {i: name for i, name in enumerate(class_names)}
        
        return model
    
    def _get_transforms(self) -> transforms.Compose:
        """Get inference transforms"""
        return transforms.Compose([
            transforms.Resize(self.img_size),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
    
    def predict(
        self,
        image: Union[str, Path, Image.Image, np.ndarray],
        return_probabilities: bool = False
    ) -> Union[str, Dict]:
        """
        Predict single image.
        
        Args:
            image: Image path, PIL Image, OpenCV image (numpy array), or numpy array
            return_probabilities: If True, return full dict with probs
        
        Returns:
            str: Class name (e.g., 'embossed' or 'devanagari')
            OR
            dict: {'prediction': str, 'confidence': float, 'probabilities': dict}
        
        Example:
            >>> classifier = PlateClassifier()
            
            # From file path
            >>> result = classifier.predict("plate.jpg")
            
            # From OpenCV
            >>> import cv2
            >>> img = cv2.imread("plate.jpg")
            >>> result = classifier.predict(img)
            
            # With probabilities
            >>> result = classifier.predict(img, return_probabilities=True)
            >>> print(result['confidence'])
        """
        # Load and convert image
        img = self._load_image(image)
        
        # Transform
        img_tensor = self.transform(img).unsqueeze(0).to(self.device)
        
        # Predict
        with torch.no_grad():
            outputs = self.model(img_tensor)
            probs = torch.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probs, 1)
        
        # Get results
        pred_class = self.idx_to_class[predicted.item()]
        conf_score = confidence.item() * 100
        
        if return_probabilities:
            return {
                'prediction': pred_class,
                'confidence': conf_score,
                'probabilities': {
                    self.idx_to_class[i]: float(probs.cpu().numpy()[0][i])
                    for i in range(len(self.class_names))
                }
            }
        else:
            return pred_class
    
    def predict_batch(
        self,
        images: Union[List[str], List[Path], List[np.ndarray]],
        return_probabilities: bool = False
    ) -> Union[List[str], List[Dict]]:
        """
        Predict multiple images.
        
        Args:
            images: List of image paths or numpy arrays (OpenCV images)
            return_probabilities: If True, return full dicts with probs
        
        Returns:
            List of predictions (str or dict)
        
        Example:
            >>> import cv2
            >>> imgs = [cv2.imread(f) for f in ["img1.jpg", "img2.jpg"]]
            >>> results = classifier.predict_batch(imgs)
        """
        results = []
        for img in images:
            try:
                result = self.predict(img, return_probabilities=return_probabilities)
                results.append(result)
            except Exception as e:
                if return_probabilities:
                    results.append({
                        'prediction': 'error',
                        'confidence': 0.0,
                        'error': str(e)
                    })
                else:
                    results.append('error')
        
        return results
    
    def predict_from_directory(
        self,
        directory: Union[str, Path],
        extensions: List[str] = None,
        return_probabilities: bool = False
    ) -> Dict[str, Union[str, Dict]]:
        """
        Predict all images in a directory.
        
        Args:
            directory: Path to image directory
            extensions: List of file extensions to include
            return_probabilities: If True, return full dicts with probs
        
        Returns:
            Dict mapping image path to prediction
        """
        if extensions is None:
            extensions = ['.jpg', '.jpeg', '.png', '.bmp']
        
        directory = Path(directory)
        image_paths = []
        for ext in extensions:
            image_paths.extend(directory.glob(f'*{ext}'))
            image_paths.extend(directory.glob(f'*{ext.upper()}'))
        
        results = {}
        for img_path in image_paths:
            try:
                result = self.predict(str(img_path), return_probabilities=return_probabilities)
                results[str(img_path)] = result
            except Exception as e:
                results[str(img_path)] = 'error'
        
        return results
    
    def _load_image(self, image: Union[str, Path, Image.Image, np.ndarray]) -> Image.Image:
        """
        Load image from various sources.
        
        Handles:
        - File paths (str, Path)
        - PIL Images
        - OpenCV images (numpy arrays in BGR format)
        - RGB numpy arrays
        """
        if isinstance(image, (str, Path)):
            # Load from file path
            if not os.path.exists(image):
                raise FileNotFoundError(f"Image not found: {image}")
            return Image.open(image).convert('RGB')
        
        elif isinstance(image, Image.Image):
            # PIL Image - convert to RGB
            return image.convert('RGB')
        
        elif isinstance(image, np.ndarray):
            # Numpy array (OpenCV or other)
            if len(image.shape) == 2:
                # Grayscale - convert to RGB
                img_rgb = np.stack([image] * 3, axis=-1)
            elif len(image.shape) == 3:
                if image.shape[2] == 1:
                    # Single channel
                    img_rgb = np.stack([image[:, :, 0]] * 3, axis=-1)
                elif image.shape[2] == 3:
                    # Check if BGR (OpenCV) or RGB
                    # OpenCV loads as BGR by default, so convert to RGB
                    img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) if self._is_opencv_bgr(image) else image
                elif image.shape[2] == 4:
                    # RGBA - drop alpha channel and convert BGR to RGB
                    img_bgr = image[:, :, :3]
                    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB) if self._is_opencv_bgr(img_bgr) else img_bgr
                else:
                    raise ValueError(f"Unsupported number of channels: {image.shape[2]}")
            else:
                raise ValueError(f"Invalid image shape: {image.shape}")
            
            return Image.fromarray(img_rgb).convert('RGB')
        
        else:
            raise TypeError(f"Unsupported image type: {type(image)}. Expected str, Path, PIL.Image, or numpy array")
    
    def _is_opencv_bgr(self, img_array: np.ndarray) -> bool:
        """
        Heuristic to detect if numpy array is BGR (OpenCV) or RGB.
        
        OpenCV images typically have:
        - Higher blue channel values in natural scenes
        - dtype of uint8
        - Values in 0-255 range
        """
        if img_array.dtype != np.uint8:
            return False
        
        if img_array.shape[2] != 3:
            return False
        
        # Check if blue channel (index 0 in BGR) has higher mean than red (index 2)
        # This is common in natural scenes loaded by OpenCV
        blue_mean = img_array[:, :, 0].mean()
        red_mean = img_array[:, :, 2].mean()
        
        # If blue > red, likely BGR (OpenCV format)
        # This is a heuristic and may not work for all images
        return blue_mean > red_mean
    
    def get_class_names(self) -> List[str]:
        """Get list of class names"""
        return self.class_names
    
    def get_model_info(self) -> Dict:
        """Get model information"""
        total_params = sum(p.numel() for p in self.model.parameters())
        return {
            'input_size': self.img_size,
            'classes': self.class_names,
            'num_classes': len(self.class_names),
            'total_parameters': total_params,
            'device': str(self.device)
        }


# ========== CONVENIENCE FUNCTIONS ==========

def predict_plate(
    image: Union[str, Path, Image.Image, np.ndarray],
    model_path: str = DEFAULT_MODEL_PATH,
    device: str = DEFAULT_DEVICE
) -> str:
    """
    Quick single-image prediction.
    
    Args:
        image: Image path, PIL Image, or numpy array (OpenCV)
        model_path: Path to model checkpoint
        device: Device to use
    
    Returns:
        str: Predicted class name
    
    Example:
        >>> import cv2
        >>> img = cv2.imread("plate.jpg")
        >>> result = predict_plate(img)
        >>> print(result)  # 'embossed'
    """
    classifier = PlateClassifier(model_path=model_path, device=device)
    return classifier.predict(image)


def predict_plates_batch(
    images: List[Union[str, Path, np.ndarray]],
    model_path: str = DEFAULT_MODEL_PATH,
    device: str = DEFAULT_DEVICE
) -> List[str]:
    """
    Quick batch prediction.
    
    Args:
        images: List of image paths or numpy arrays (OpenCV)
        model_path: Path to model checkpoint
        device: Device to use
    
    Returns:
        List[str]: List of predicted class names
    
    Example:
        >>> import cv2
        >>> imgs = [cv2.imread(f) for f in ["img1.jpg", "img2.jpg"]]
        >>> results = predict_plates_batch(imgs)
    """
    classifier = PlateClassifier(model_path=model_path, device=device)
    return classifier.predict_batch(images)


# ========== EXAMPLE USAGE ==========
if __name__ == "__main__":
    import cv2
    
    print("=" * 80)
    print("EXAMPLE 1: OpenCV Image Prediction")
    print("=" * 80)
    
    classifier = PlateClassifier()
    
    # Load with OpenCV
    img = cv2.imread("test_plate.jpg")
    result = classifier.predict(img)
    print(f"Prediction: {result}\n")
    
    print("=" * 80)
    print("EXAMPLE 2: OpenCV with Probabilities")
    print("=" * 80)
    
    result = classifier.predict(img, return_probabilities=True)
    print(f"Prediction: {result['prediction']}")
    print(f"Confidence: {result['confidence']:.2f}%")
    print(f"Probabilities: {result['probabilities']}\n")
    
    print("=" * 80)
    print("EXAMPLE 3: Batch with OpenCV Images")
    print("=" * 80)
    
    images = [cv2.imread(f) for f in ["plate1.jpg", "plate2.jpg", "plate3.jpg"]]
    results = classifier.predict_batch(images)
    for i, pred in enumerate(results):
        print(f"Image {i+1}: {pred}")
    print()
    
    print("=" * 80)
    print("EXAMPLE 4: Quick One-Liner with OpenCV")
    print("=" * 80)
    
    img = cv2.imread("test_plate.jpg")
    result = predict_plate(img)
    print(f"Prediction: {result}\n")
