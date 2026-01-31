"""
Adversarial Defense Utilities.

Provides defense mechanisms against adversarial perturbations
in images and videos.

Author: Misinformation Detection Team
Version: 1.0.0
"""

from PIL import Image, ImageFilter
import numpy as np
from typing import Dict, Optional, Union
import io
import logging

logger = logging.getLogger(__name__)


class AdversarialDefense:
    """
    Defense mechanisms against adversarial attacks.
    """
    
    def __init__(
        self,
        blur_radius_low: float = 0.5,
        blur_radius_medium: float = 1.0,
        blur_radius_high: float = 1.5
    ):
        self.blur_radii = {
            "low": blur_radius_low,
            "medium": blur_radius_medium,
            "high": blur_radius_high
        }
    
    def defend(
        self,
        image: Image.Image,
        level: str = "medium"
    ) -> Image.Image:
        """
        Apply adversarial defense transformations.
        
        Args:
            image: Input image
            level: Defense level ('low', 'medium', 'high')
        
        Returns:
            Defended image
        """
        if level not in self.blur_radii:
            level = "medium"
        
        defended = image.copy()
        
        if level in ["medium", "high"]:
            radius = self.blur_radii[level]
            defended = defended.filter(ImageFilter.GaussianBlur(radius=radius))
        
        if level == "high":
            defended = self._bilateral_filter(defended)
        
        defended = defended.resize((512, 512), Image.Resampling.LANCZOS)
        
        return defended
    
    def _bilateral_filter(self, image: Image.Image) -> Image.Image:
        """Apply bilateral filtering for edge-preserving smoothing."""
        try:
            import cv2
            img_array = np.array(image)
            filtered = cv2.bilateralFilter(img_array, 9, 75, 75)
            return Image.fromarray(filtered)
        except ImportError:
            return image.filter(ImageFilter.SMOOTH)
    
    def simulate_attack(
        self,
        image: Image.Image,
        attack_type: str = "noise"
    ) -> Image.Image:
        """
        Simulate adversarial attack for testing.
        
        Args:
            image: Input image
            attack_type: Type of attack ('noise', 'jpeg', 'blur')
        
        Returns:
            Attacked image
        """
        img_array = np.array(image).astype(np.float32)
        
        if attack_type == "noise":
            noise = np.random.normal(0, 25, img_array.shape)
            img_array = np.clip(img_array + noise, 0, 255)
        
        elif attack_type == "jpeg":
            buffer = io.BytesIO()
            image.save(buffer, format="JPEG", quality=30)
            buffer.seek(0)
            return Image.open(buffer).convert("RGB")
        
        elif attack_type == "blur":
            return image.filter(ImageFilter.GaussianBlur(radius=3))
        
        return Image.fromarray(img_array.astype(np.uint8))
    
    def compare_robustness(
        self,
        image: Image.Image,
        detector_func,
        attack_types: list = None
    ) -> Dict:
        """
        Compare detection results with and without adversarial defense.
        
        Args:
            image: Input image
            detector_func: Detection function
            attack_types: List of attack types to test
        
        Returns:
            Comparison results
        """
        if attack_types is None:
            attack_types = ["noise", "jpeg", "blur"]
        
        results = {
            "original": detector_func(image),
            "defended_original": detector_func(self.defend(image)),
            "attacks": {}
        }
        
        for attack in attack_types:
            attacked = self.simulate_attack(image, attack)
            defended_attacked = self.defend(attacked)
            
            results["attacks"][attack] = {
                "without_defense": detector_func(attacked),
                "with_defense": detector_func(defended_attacked)
            }
        
        return results
