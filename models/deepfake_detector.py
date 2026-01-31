"""
Deepfake Detection for Video Analysis.

This module provides deepfake detection capabilities using face
analysis and temporal consistency checks.

Author: Misinformation Detection Team
Version: 1.0.0
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
import numpy as np
from typing import Optional, Union, Dict, List, Tuple
import cv2
import logging

logger = logging.getLogger(__name__)


class FaceDetector:
    """Simple face detector using OpenCV's cascade classifier."""
    
    def __init__(self):
        """Initialize face detector with cascade classifier."""
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
    
    def detect_faces(
        self,
        image: Union[Image.Image, np.ndarray],
        min_size: Tuple[int, int] = (50, 50)
    ) -> List[Tuple[int, int, int, int]]:
        """
        Detect faces in an image.
        
        Args:
            image: PIL Image or numpy array
            min_size: Minimum face size
            
        Returns:
            List of face bounding boxes (x, y, w, h)
        """
        if isinstance(image, Image.Image):
            image = np.array(image)
        
        # Convert to grayscale
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image
        
        # Detect faces
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=min_size
        )
        
        return [tuple(face) for face in faces]
    
    def extract_faces(
        self,
        image: Union[Image.Image, np.ndarray],
        target_size: Tuple[int, int] = (224, 224),
        padding: float = 0.3
    ) -> List[np.ndarray]:
        """
        Extract and resize face regions.
        
        Args:
            image: Input image
            target_size: Size to resize faces to
            padding: Padding around face region
            
        Returns:
            List of extracted face images
        """
        if isinstance(image, Image.Image):
            image = np.array(image)
        
        faces = self.detect_faces(image)
        extracted = []
        
        height, width = image.shape[:2]
        
        for (x, y, w, h) in faces:
            # Add padding
            pad_w = int(w * padding)
            pad_h = int(h * padding)
            
            x1 = max(0, x - pad_w)
            y1 = max(0, y - pad_h)
            x2 = min(width, x + w + pad_w)
            y2 = min(height, y + h + pad_h)
            
            # Extract and resize face
            face = image[y1:y2, x1:x2]
            if face.size > 0:
                face = cv2.resize(face, target_size)
                extracted.append(face)
        
        return extracted


class XceptionBlock(nn.Module):
    """Xception-style block for feature extraction."""
    
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        
        self.skip = nn.Conv2d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()
        self.stride = stride
        
        if stride > 1:
            self.pool = nn.MaxPool2d(stride)
    
    def forward(self, x):
        residual = self.skip(x)
        
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        
        if self.stride > 1:
            out = self.pool(out)
            residual = self.pool(residual)
        
        return F.relu(out + residual)


class SimpleDeepfakeClassifier(nn.Module):
    """Simple CNN-based deepfake classifier."""
    
    def __init__(self, num_classes: int = 2):
        super().__init__()
        
        self.features = nn.Sequential(
            # Entry flow
            nn.Conv2d(3, 32, 3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            
            # Xception blocks
            XceptionBlock(64, 128, stride=2),
            XceptionBlock(128, 256, stride=2),
            XceptionBlock(256, 512, stride=2),
            XceptionBlock(512, 728, stride=2),
            
            # Exit flow
            XceptionBlock(728, 1024),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.5),
            nn.Linear(1024, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )
    
    def forward(self, x):
        features = self.features(x)
        return self.classifier(features)


class DeepfakeDetector:
    """
    Deepfake detector for video and image analysis.
    
    Uses face detection and a CNN classifier to identify
    manipulated facial content in videos.
    
    Attributes:
        device (str): Device for inference
        threshold (float): Detection threshold
        
    Example:
        >>> detector = DeepfakeDetector()
        >>> result = detector.detect_frame(video_frame)
        >>> print(f"Deepfake probability: {result['deepfake_probability']:.1%}")
    """
    
    def __init__(
        self,
        device: Optional[str] = None,
        threshold: float = 0.60
    ):
        """
        Initialize DeepfakeDetector.
        
        Args:
            device: Device for inference
            threshold: Detection threshold
        """
        self.threshold = threshold
        
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
        
        logger.info(f"Initializing DeepfakeDetector on {self.device}")
        
        # Initialize face detector
        self.face_detector = FaceDetector()
        
        # Initialize classifier
        self.model = SimpleDeepfakeClassifier()
        self.model.to(self.device)
        self.model.eval()
        
        # Initialize with random weights (would be replaced with trained weights)
        # In production, load pretrained weights here
        self._initialize_weights()
        
        logger.info("DeepfakeDetector initialized")
    
    def _initialize_weights(self):
        """Initialize model weights."""
        for m in self.model.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)
    
    def detect_frame(
        self,
        frame: Union[Image.Image, np.ndarray]
    ) -> Dict:
        """
        Detect deepfakes in a single frame.
        
        Args:
            frame: Image frame to analyze
            
        Returns:
            dict: Detection results
        """
        if isinstance(frame, np.ndarray):
            frame = Image.fromarray(frame)
        
        frame_np = np.array(frame.convert("RGB"))
        
        # Detect and extract faces
        faces = self.face_detector.extract_faces(frame_np)
        
        if len(faces) == 0:
            return {
                "is_deepfake": False,
                "deepfake_probability": 0.0,
                "real_probability": 1.0,
                "confidence": 0.0,
                "faces_detected": 0,
                "face_results": [],
                "details": "No faces detected in frame"
            }
        
        # Analyze each face
        face_results = []
        deepfake_probs = []
        
        for i, face in enumerate(faces):
            result = self._analyze_face(face)
            result["face_index"] = i
            face_results.append(result)
            deepfake_probs.append(result["deepfake_probability"])
        
        # Aggregate results (max probability among faces)
        max_deepfake_prob = max(deepfake_probs)
        is_deepfake = max_deepfake_prob >= self.threshold
        
        return {
            "is_deepfake": is_deepfake,
            "deepfake_probability": max_deepfake_prob,
            "real_probability": 1 - max_deepfake_prob,
            "confidence": max_deepfake_prob if is_deepfake else (1 - max_deepfake_prob),
            "faces_detected": len(faces),
            "face_results": face_results,
            "details": self._get_detection_details(max_deepfake_prob, is_deepfake, len(faces))
        }
    
    def _analyze_face(self, face: np.ndarray) -> Dict:
        """Analyze a single face for deepfake indicators."""
        try:
            # Preprocess
            face_tensor = self._preprocess_face(face)
            
            # Run inference
            with torch.no_grad():
                logits = self.model(face_tensor)
                probs = F.softmax(logits, dim=-1)
            
            probs = probs.cpu().numpy().squeeze()
            real_prob = float(probs[0])
            deepfake_prob = float(probs[1])
            
            return {
                "deepfake_probability": deepfake_prob,
                "real_probability": real_prob,
                "is_deepfake": deepfake_prob >= self.threshold
            }
            
        except Exception as e:
            logger.error(f"Error analyzing face: {e}")
            return {
                "deepfake_probability": 0.0,
                "real_probability": 1.0,
                "is_deepfake": False
            }
    
    def _preprocess_face(self, face: np.ndarray) -> torch.Tensor:
        """Preprocess face for model input."""
        # Resize to 224x224
        face = cv2.resize(face, (224, 224))
        
        # Normalize
        face = face.astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        face = (face - mean) / std
        
        # Convert to tensor
        face = torch.from_numpy(face).permute(2, 0, 1).unsqueeze(0)
        return face.float().to(self.device)
    
    def _get_detection_details(
        self,
        prob: float,
        is_deepfake: bool,
        face_count: int
    ) -> str:
        """Get human-readable detection details."""
        if is_deepfake:
            if prob >= 0.9:
                level = "Very high"
            elif prob >= 0.8:
                level = "High"
            elif prob >= 0.7:
                level = "Moderate"
            else:
                level = "Low"
            return f"{level} likelihood of facial manipulation. {face_count} face(s) analyzed."
        else:
            return f"No significant manipulation detected. {face_count} face(s) analyzed appear genuine."
    
    def analyze_video_frames(
        self,
        frames: List[Union[Image.Image, np.ndarray]]
    ) -> Dict:
        """
        Analyze multiple video frames for deepfakes.
        
        Args:
            frames: List of video frames
            
        Returns:
            dict: Aggregated analysis results
        """
        frame_results = []
        deepfake_probs = []
        
        for i, frame in enumerate(frames):
            result = self.detect_frame(frame)
            result["frame_index"] = i
            frame_results.append(result)
            deepfake_probs.append(result["deepfake_probability"])
        
        # Calculate statistics
        avg_prob = np.mean(deepfake_probs)
        max_prob = np.max(deepfake_probs)
        min_prob = np.min(deepfake_probs)
        std_prob = np.std(deepfake_probs)
        
        # Identify suspicious frames
        suspicious_frames = [
            i for i, prob in enumerate(deepfake_probs)
            if prob >= self.threshold
        ]
        
        # Majority voting
        is_deepfake_list = [r["is_deepfake"] for r in frame_results]
        deepfake_count = sum(is_deepfake_list)
        is_deepfake_majority = deepfake_count > len(frames) / 2
        
        # Temporal consistency check
        temporal_consistency = self._check_temporal_consistency(deepfake_probs)
        
        return {
            "frame_count": len(frames),
            "average_deepfake_probability": avg_prob,
            "max_deepfake_probability": max_prob,
            "min_deepfake_probability": min_prob,
            "std_deepfake_probability": std_prob,
            "frames_detected_as_deepfake": deepfake_count,
            "is_deepfake_majority": is_deepfake_majority,
            "is_deepfake": is_deepfake_majority or max_prob >= 0.85,
            "suspicious_frame_indices": suspicious_frames,
            "temporal_consistency": temporal_consistency,
            "frame_results": frame_results,
            "details": self._get_video_details(avg_prob, is_deepfake_majority, len(frames))
        }
    
    def _check_temporal_consistency(self, probs: List[float]) -> Dict:
        """Check temporal consistency of predictions across frames."""
        if len(probs) < 2:
            return {"score": 1.0, "level": "insufficient_data"}
        
        # Calculate variance and sudden changes
        std = np.std(probs)
        diffs = np.abs(np.diff(probs))
        max_jump = np.max(diffs) if len(diffs) > 0 else 0
        avg_jump = np.mean(diffs) if len(diffs) > 0 else 0
        
        # Consistency score (lower variance = more consistent)
        consistency_score = 1 - min(std, 0.5) * 2
        
        if consistency_score > 0.8:
            level = "highly_consistent"
        elif consistency_score > 0.5:
            level = "moderately_consistent"
        else:
            level = "inconsistent"
        
        return {
            "score": consistency_score,
            "level": level,
            "std": std,
            "max_jump": max_jump,
            "avg_jump": avg_jump
        }
    
    def _get_video_details(
        self,
        avg_prob: float,
        is_deepfake: bool,
        frame_count: int
    ) -> str:
        """Get video analysis details."""
        if is_deepfake:
            return (f"Video likely contains deepfake content. "
                   f"Analysis of {frame_count} frames shows average manipulation "
                   f"probability of {avg_prob:.1%}.")
        else:
            return (f"Video appears authentic. "
                   f"Analysis of {frame_count} frames shows average manipulation "
                   f"probability of {avg_prob:.1%}.")
    
    def __repr__(self) -> str:
        return f"DeepfakeDetector(device='{self.device}', threshold={self.threshold})"
