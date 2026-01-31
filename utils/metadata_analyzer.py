"""
Metadata Analyzer for extracting EXIF data and detecting editing signatures.

This module analyzes image metadata to detect manipulation indicators,
editing software signatures, and extract contextual information.

Author: Misinformation Detection Team
Version: 1.0.0
"""

import io
import json
import logging
from PIL import Image
from PIL.ExifTags import TAGS, GPSTAGS
from typing import Dict, Optional, Union, List
from datetime import datetime
from pathlib import Path

logger = logging.getLogger(__name__)


# Known editing software signatures
EDITING_SOFTWARE = {
    "adobe": ["Adobe Photoshop", "Adobe Lightroom", "Adobe Illustrator", "Photoshop"],
    "gimp": ["GIMP", "GNU Image Manipulation Program"],
    "paint": ["Paint.NET", "MS Paint", "Paint Shop Pro", "Corel Paint"],
    "canva": ["Canva"],
    "affinity": ["Affinity Photo", "Affinity Designer"],
    "snapseed": ["Snapseed"],
    "picsart": ["PicsArt"],
    "lightroom": ["Lightroom"],
    "capture_one": ["Capture One"],
    "darktable": ["darktable"],
    "rawtherapee": ["RawTherapee"],
    "ai_generators": [
        "DALL-E", "Midjourney", "Stable Diffusion", "StableDiffusion",
        "Leonardo AI", "Firefly", "Adobe Firefly", "Bing Image Creator"
    ]
}

# Suspicious metadata patterns
SUSPICIOUS_PATTERNS = [
    "Generated", "AI", "Artificial", "Synthetic", "Created by AI",
    "txt2img", "img2img", "ComfyUI", "Automatic1111", "WebUI"
]


class MetadataAnalyzer:
    """
    Analyzer for extracting and analyzing image metadata.
    
    Extracts EXIF data, detects editing software, and identifies
    potential manipulation indicators.
    """
    
    def __init__(self):
        """Initialize the metadata analyzer."""
        logger.info("MetadataAnalyzer initialized")
    
    def analyze(
        self,
        image: Union[Image.Image, str, bytes]
    ) -> Dict:
        """
        Analyze image metadata comprehensively.
        
        Args:
            image: PIL Image, file path, or bytes
            
        Returns:
            dict: Metadata analysis results
        """
        try:
            # Load image
            pil_image = self._load_image(image)
            if pil_image is None:
                return self._empty_result()
            
            # Extract EXIF data
            exif_data = self._extract_exif(pil_image)
            
            # Detect editing software
            software_info = self._detect_software(exif_data)
            
            # Check for AI generation indicators
            ai_indicators = self._check_ai_indicators(exif_data)
            
            # Extract GPS if available
            gps_info = self._extract_gps(exif_data)
            
            # Analyze metadata completeness
            completeness = self._analyze_completeness(exif_data)
            
            # Check for suspicious patterns
            suspicious = self._check_suspicious_patterns(exif_data)
            
            # Determine manipulation likelihood
            manipulation_score = self._calculate_manipulation_score(
                software_info, ai_indicators, completeness, suspicious
            )
            
            return {
                "has_metadata": bool(exif_data),
                "exif_data": exif_data,
                "creation_date": exif_data.get("DateTimeOriginal") or exif_data.get("DateTime"),
                "camera_make": exif_data.get("Make"),
                "camera_model": exif_data.get("Model"),
                "software_used": software_info.get("software"),
                "is_edited": software_info.get("is_edited", False),
                "editing_software_detected": software_info.get("editing_software", []),
                "ai_generation_indicators": ai_indicators,
                "is_likely_ai_generated": ai_indicators.get("is_likely_ai", False),
                "gps_location": gps_info,
                "has_gps": bool(gps_info.get("latitude")),
                "metadata_completeness": completeness,
                "suspicious_patterns": suspicious,
                "manipulation_score": manipulation_score,
                "manipulation_likelihood": self._score_to_level(manipulation_score),
                "details": self._generate_summary(
                    software_info, ai_indicators, completeness, manipulation_score
                )
            }
            
        except Exception as e:
            logger.error(f"Metadata analysis error: {e}")
            return self._empty_result()
    
    def _load_image(
        self,
        image: Union[Image.Image, str, bytes]
    ) -> Optional[Image.Image]:
        """Load image from various sources."""
        try:
            if isinstance(image, Image.Image):
                return image
            elif isinstance(image, str):
                return Image.open(image)
            elif isinstance(image, bytes):
                return Image.open(io.BytesIO(image))
            return None
        except Exception as e:
            logger.error(f"Failed to load image: {e}")
            return None
    
    def _extract_exif(self, image: Image.Image) -> Dict:
        """Extract EXIF data from image."""
        exif_data = {}
        
        try:
            # Get EXIF info
            exif_info = image._getexif()
            if exif_info:
                for tag_id, value in exif_info.items():
                    tag = TAGS.get(tag_id, tag_id)
                    # Convert bytes to string if possible
                    if isinstance(value, bytes):
                        try:
                            value = value.decode('utf-8', errors='ignore')
                        except:
                            value = str(value)
                    exif_data[tag] = value
            
            # Also check image info
            if hasattr(image, 'info') and image.info:
                for key, value in image.info.items():
                    if key not in exif_data:
                        if isinstance(value, bytes):
                            try:
                                value = value.decode('utf-8', errors='ignore')
                            except:
                                value = str(value)
                        exif_data[key] = value
                        
        except Exception as e:
            logger.warning(f"EXIF extraction warning: {e}")
        
        return exif_data
    
    def _detect_software(self, exif_data: Dict) -> Dict:
        """Detect editing software from metadata."""
        result = {
            "software": None,
            "is_edited": False,
            "editing_software": [],
            "editing_category": None
        }
        
        # Check Software field
        software = exif_data.get("Software", "")
        if software:
            result["software"] = software
            
            # Check against known editing software
            for category, programs in EDITING_SOFTWARE.items():
                for program in programs:
                    if program.lower() in str(software).lower():
                        result["is_edited"] = True
                        result["editing_software"].append(program)
                        result["editing_category"] = category
        
        # Check ProcessingSoftware field
        processing = exif_data.get("ProcessingSoftware", "")
        if processing:
            for category, programs in EDITING_SOFTWARE.items():
                for program in programs:
                    if program.lower() in str(processing).lower():
                        result["is_edited"] = True
                        if program not in result["editing_software"]:
                            result["editing_software"].append(program)
        
        # Check HistorySoftwareAgent (Adobe specific)
        history = exif_data.get("HistorySoftwareAgent", "")
        if history:
            for category, programs in EDITING_SOFTWARE.items():
                for program in programs:
                    if program.lower() in str(history).lower():
                        result["is_edited"] = True
                        if program not in result["editing_software"]:
                            result["editing_software"].append(program)
        
        return result
    
    def _check_ai_indicators(self, exif_data: Dict) -> Dict:
        """Check for AI generation indicators."""
        result = {
            "is_likely_ai": False,
            "indicators": [],
            "confidence": 0.0
        }
        
        # Check for AI generator software
        software = str(exif_data.get("Software", "")).lower()
        for program in EDITING_SOFTWARE["ai_generators"]:
            if program.lower() in software:
                result["is_likely_ai"] = True
                result["indicators"].append(f"AI software detected: {program}")
                result["confidence"] = 0.9
        
        # Check comments and descriptions
        for field in ["ImageDescription", "UserComment", "Comment", "Description"]:
            value = str(exif_data.get(field, "")).lower()
            for pattern in SUSPICIOUS_PATTERNS:
                if pattern.lower() in value:
                    result["indicators"].append(f"Suspicious pattern in {field}: {pattern}")
                    result["confidence"] = max(result["confidence"], 0.6)
        
        # Check for SD/Comfy parameters in PNG info
        parameters = str(exif_data.get("parameters", ""))
        if any(kw in parameters for kw in ["steps:", "sampler:", "cfg scale:", "seed:"]):
            result["is_likely_ai"] = True
            result["indicators"].append("Stable Diffusion generation parameters detected")
            result["confidence"] = 0.95
        
        # Check for lack of camera metadata (suspicious for photos)
        if not exif_data.get("Make") and not exif_data.get("Model"):
            if not exif_data.get("DateTimeOriginal"):
                result["indicators"].append("No camera or date information (common in AI images)")
                result["confidence"] = max(result["confidence"], 0.3)
        
        if result["confidence"] > 0.5:
            result["is_likely_ai"] = True
        
        return result
    
    def _extract_gps(self, exif_data: Dict) -> Dict:
        """Extract GPS coordinates from EXIF."""
        gps_info = {
            "latitude": None,
            "longitude": None,
            "altitude": None,
            "formatted": None
        }
        
        try:
            gps_data = exif_data.get("GPSInfo", {})
            
            if gps_data:
                # Extract latitude
                if 2 in gps_data:  # GPSLatitude
                    lat = gps_data[2]
                    lat_ref = gps_data.get(1, 'N')  # GPSLatitudeRef
                    if isinstance(lat, tuple) and len(lat) >= 3:
                        latitude = lat[0] + lat[1]/60 + lat[2]/3600
                        if lat_ref == 'S':
                            latitude = -latitude
                        gps_info["latitude"] = latitude
                
                # Extract longitude
                if 4 in gps_data:  # GPSLongitude
                    lon = gps_data[4]
                    lon_ref = gps_data.get(3, 'E')  # GPSLongitudeRef
                    if isinstance(lon, tuple) and len(lon) >= 3:
                        longitude = lon[0] + lon[1]/60 + lon[2]/3600
                        if lon_ref == 'W':
                            longitude = -longitude
                        gps_info["longitude"] = longitude
                
                # Extract altitude
                if 6 in gps_data:  # GPSAltitude
                    gps_info["altitude"] = gps_data[6]
                
                # Format readable
                if gps_info["latitude"] and gps_info["longitude"]:
                    gps_info["formatted"] = f"{gps_info['latitude']:.6f}, {gps_info['longitude']:.6f}"
                    
        except Exception as e:
            logger.warning(f"GPS extraction warning: {e}")
        
        return gps_info
    
    def _analyze_completeness(self, exif_data: Dict) -> Dict:
        """Analyze metadata completeness."""
        essential_fields = [
            "Make", "Model", "DateTimeOriginal", "ExposureTime",
            "FNumber", "ISOSpeedRatings", "FocalLength"
        ]
        
        present = sum(1 for field in essential_fields if field in exif_data)
        total = len(essential_fields)
        score = present / total
        
        return {
            "score": score,
            "level": "complete" if score > 0.7 else "partial" if score > 0.3 else "minimal",
            "fields_present": present,
            "fields_total": total,
            "missing_fields": [f for f in essential_fields if f not in exif_data]
        }
    
    def _check_suspicious_patterns(self, exif_data: Dict) -> List[str]:
        """Check for suspicious metadata patterns."""
        suspicious = []
        
        # Check for future dates
        date_str = exif_data.get("DateTimeOriginal") or exif_data.get("DateTime")
        if date_str:
            try:
                if isinstance(date_str, str):
                    date = datetime.strptime(date_str, "%Y:%m:%d %H:%M:%S")
                    if date > datetime.now():
                        suspicious.append("Future date detected in metadata")
            except:
                pass
        
        # Check for inconsistent dates
        original = exif_data.get("DateTimeOriginal")
        modified = exif_data.get("DateTime")
        if original and modified and original != modified:
            suspicious.append("Original and modification dates differ")
        
        # Check for stripped GPS
        if exif_data.get("GPSInfo") == {}:
            suspicious.append("GPS data was stripped")
        
        return suspicious
    
    def _calculate_manipulation_score(
        self,
        software_info: Dict,
        ai_indicators: Dict,
        completeness: Dict,
        suspicious: List[str]
    ) -> float:
        """Calculate overall manipulation likelihood score."""
        score = 0.0
        
        # Editing software detected
        if software_info.get("is_edited"):
            score += 0.2
        
        # AI generation indicators
        score += ai_indicators.get("confidence", 0) * 0.4
        
        # Low metadata completeness
        if completeness.get("score", 1) < 0.3:
            score += 0.2
        
        # Suspicious patterns
        score += len(suspicious) * 0.1
        
        return min(1.0, score)
    
    def _score_to_level(self, score: float) -> str:
        """Convert score to human-readable level."""
        if score >= 0.7:
            return "high"
        elif score >= 0.4:
            return "medium"
        return "low"
    
    def _generate_summary(
        self,
        software_info: Dict,
        ai_indicators: Dict,
        completeness: Dict,
        manipulation_score: float
    ) -> str:
        """Generate a summary of the metadata analysis."""
        parts = []
        
        if ai_indicators.get("is_likely_ai"):
            parts.append("AI generation indicators detected in metadata.")
        
        if software_info.get("is_edited"):
            sw = ", ".join(software_info.get("editing_software", []))
            parts.append(f"Editing software detected: {sw}.")
        
        if completeness.get("level") == "minimal":
            parts.append("Minimal camera metadata (common in edited/AI images).")
        elif completeness.get("level") == "complete":
            parts.append("Complete camera metadata suggests authentic capture.")
        
        if manipulation_score >= 0.7:
            parts.append("High likelihood of manipulation.")
        elif manipulation_score >= 0.4:
            parts.append("Moderate likelihood of manipulation.")
        else:
            parts.append("Low manipulation indicators.")
        
        return " ".join(parts) if parts else "No significant metadata findings."
    
    def _empty_result(self) -> Dict:
        """Return empty result structure."""
        return {
            "has_metadata": False,
            "exif_data": {},
            "creation_date": None,
            "camera_make": None,
            "camera_model": None,
            "software_used": None,
            "is_edited": False,
            "editing_software_detected": [],
            "ai_generation_indicators": {"is_likely_ai": False, "indicators": []},
            "is_likely_ai_generated": False,
            "gps_location": {},
            "has_gps": False,
            "metadata_completeness": {"score": 0, "level": "none"},
            "suspicious_patterns": [],
            "manipulation_score": 0.0,
            "manipulation_likelihood": "unknown",
            "details": "Unable to extract metadata"
        }
