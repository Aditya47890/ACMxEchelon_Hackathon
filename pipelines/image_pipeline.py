"""
Image Processing Pipeline.

Handles image validation, preprocessing, and preparation for analysis.

Author: Misinformation Detection Team
Version: 1.0.0
"""

import io
from PIL import Image, ExifTags
import numpy as np
from typing import Optional, Tuple, Dict, Union
from dataclasses import dataclass
from pathlib import Path
import logging
import hashlib

logger = logging.getLogger(__name__)


@dataclass
class ProcessedImage:
    """Container for processed image data."""
    image: Image.Image
    original_size: Tuple[int, int]
    processed_size: Tuple[int, int]
    format: str
    mode: str
    file_size_bytes: int
    hash: str
    exif_data: Dict
    is_valid: bool
    error_message: Optional[str] = None


class ImagePipeline:
    """Pipeline for image preprocessing and validation."""
    
    SUPPORTED_FORMATS = {'JPEG', 'JPG', 'PNG', 'WEBP', 'BMP', 'GIF'}
    
    def __init__(
        self,
        target_size: Tuple[int, int] = (512, 512),
        max_file_size_mb: int = 10,
        preserve_aspect_ratio: bool = True
    ):
        self.target_size = target_size
        self.max_file_size_mb = max_file_size_mb
        self.max_file_size_bytes = max_file_size_mb * 1024 * 1024
        self.preserve_aspect_ratio = preserve_aspect_ratio
    
    def process(self, image_source: Union[str, Path, Image.Image, bytes, io.BytesIO]) -> ProcessedImage:
        """Process an image through the full pipeline."""
        try:
            image, file_size = self._load_image(image_source)
            is_valid, error = self._validate(image, file_size)
            
            if not is_valid:
                return ProcessedImage(
                    image=image, original_size=image.size, processed_size=image.size,
                    format=image.format or "UNKNOWN", mode=image.mode,
                    file_size_bytes=file_size, hash="", exif_data={},
                    is_valid=False, error_message=error
                )
            
            original_size = image.size
            original_format = image.format or "UNKNOWN"
            exif_data = self._extract_exif(image)
            
            if image.mode != 'RGB':
                image = image.convert('RGB')
            
            image = self._resize(image)
            image_hash = self._compute_hash(image)
            
            return ProcessedImage(
                image=image, original_size=original_size, processed_size=image.size,
                format=original_format, mode='RGB', file_size_bytes=file_size,
                hash=image_hash, exif_data=exif_data, is_valid=True
            )
        except Exception as e:
            logger.error(f"Error processing image: {e}")
            placeholder = Image.new('RGB', self.target_size, color='gray')
            return ProcessedImage(
                image=placeholder, original_size=(0, 0), processed_size=self.target_size,
                format="ERROR", mode='RGB', file_size_bytes=0, hash="",
                exif_data={}, is_valid=False, error_message=str(e)
            )
    
    def _load_image(self, source) -> Tuple[Image.Image, int]:
        """Load image from various sources."""
        if isinstance(source, Image.Image):
            buffer = io.BytesIO()
            source.save(buffer, format='PNG')
            return source.copy(), buffer.tell()
        if isinstance(source, (str, Path)):
            path = Path(source)
            return Image.open(path), path.stat().st_size
        if isinstance(source, bytes):
            return Image.open(io.BytesIO(source)), len(source)
        if isinstance(source, io.BytesIO):
            source.seek(0, 2)
            size = source.tell()
            source.seek(0)
            return Image.open(source), size
        raise ValueError(f"Unsupported image source type: {type(source)}")
    
    def _validate(self, image: Image.Image, file_size: int) -> Tuple[bool, Optional[str]]:
        """Validate image meets requirements."""
        if file_size > self.max_file_size_bytes:
            return False, f"File size exceeds {self.max_file_size_mb}MB limit"
        if image.size[0] < 10 or image.size[1] < 10:
            return False, "Image too small"
        return True, None
    
    def _resize(self, image: Image.Image) -> Image.Image:
        """Resize image to target dimensions."""
        if self.preserve_aspect_ratio:
            image.thumbnail(self.target_size, Image.Resampling.LANCZOS)
            if image.size != self.target_size:
                new_image = Image.new('RGB', self.target_size, color='black')
                paste_x = (self.target_size[0] - image.size[0]) // 2
                paste_y = (self.target_size[1] - image.size[1]) // 2
                new_image.paste(image, (paste_x, paste_y))
                return new_image
            return image
        return image.resize(self.target_size, Image.Resampling.LANCZOS)
    
    def _extract_exif(self, image: Image.Image) -> Dict:
        """Extract EXIF metadata from image."""
        exif_data = {}
        try:
            exif = image._getexif()
            if exif:
                for tag_id, value in exif.items():
                    tag = ExifTags.TAGS.get(tag_id, tag_id)
                    exif_data[str(tag)] = str(value)[:100]
        except Exception:
            pass
        return exif_data
    
    def _compute_hash(self, image: Image.Image) -> str:
        """Compute hash of image."""
        try:
            import imagehash
            return str(imagehash.phash(image))
        except ImportError:
            buffer = io.BytesIO()
            image.save(buffer, format='PNG')
            return hashlib.md5(buffer.getvalue()).hexdigest()[:16]
    
    def compute_perceptual_hash(self, image: Union[Image.Image, str]) -> str:
        """Compute perceptual hash for comparison."""
        if isinstance(image, str):
            image = Image.open(image).convert('RGB')
        try:
            import imagehash
            return str(imagehash.phash(image))
        except ImportError:
            small = image.resize((8, 8)).convert('L')
            pixels = list(small.getdata())
            avg = sum(pixels) / len(pixels)
            bits = ''.join('1' if p > avg else '0' for p in pixels)
            return hex(int(bits, 2))[2:].zfill(16)
