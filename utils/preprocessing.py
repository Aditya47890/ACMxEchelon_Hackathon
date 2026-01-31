"""
Preprocessing utilities for images and video frames.

Author: Misinformation Detection Team
Version: 1.0.0
"""

from PIL import Image
import numpy as np
from typing import Tuple, Union
import io


def preprocess_image(
    image: Union[Image.Image, np.ndarray, bytes],
    target_size: Tuple[int, int] = (512, 512),
    normalize: bool = False
) -> Image.Image:
    """
    Preprocess image for model input.
    
    Args:
        image: Input image (PIL, numpy, or bytes)
        target_size: Target dimensions
        normalize: Whether to apply normalization
    
    Returns:
        Preprocessed PIL Image
    """
    if isinstance(image, bytes):
        image = Image.open(io.BytesIO(image))
    elif isinstance(image, np.ndarray):
        image = Image.fromarray(image)
    
    if image.mode != 'RGB':
        image = image.convert('RGB')
    
    image.thumbnail(target_size, Image.Resampling.LANCZOS)
    
    if image.size != target_size:
        new_image = Image.new('RGB', target_size, (0, 0, 0))
        x = (target_size[0] - image.size[0]) // 2
        y = (target_size[1] - image.size[1]) // 2
        new_image.paste(image, (x, y))
        image = new_image
    
    return image


def preprocess_video_frame(
    frame: np.ndarray,
    target_size: Tuple[int, int] = (512, 512)
) -> Image.Image:
    """
    Preprocess a video frame.
    
    Args:
        frame: Video frame as numpy array
        target_size: Target dimensions
    
    Returns:
        Preprocessed PIL Image
    """
    if len(frame.shape) == 2:
        frame = np.stack([frame] * 3, axis=-1)
    
    if frame.shape[2] == 4:
        frame = frame[:, :, :3]
    
    pil_image = Image.fromarray(frame)
    return preprocess_image(pil_image, target_size)


def normalize_for_model(
    image: Image.Image,
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
    std: Tuple[float, float, float] = (0.229, 0.224, 0.225)
) -> np.ndarray:
    """
    Normalize image for neural network input.
    
    Args:
        image: PIL Image
        mean: Normalization mean
        std: Normalization std
    
    Returns:
        Normalized numpy array
    """
    img_array = np.array(image).astype(np.float32) / 255.0
    mean = np.array(mean)
    std = np.array(std)
    normalized = (img_array - mean) / std
    return normalized
