"""
Context Analyzer for out-of-context media detection.

Author: Misinformation Detection Team
Version: 1.0.0
"""

import json
from pathlib import Path
from typing import Dict, Optional, List
import logging

logger = logging.getLogger(__name__)


class ContextAnalyzer:
    """Analyzer for out-of-context media detection using reverse lookup."""
    
    def __init__(self, index_path: Optional[str] = None):
        """Initialize with indexed images database."""
        self.index_path = index_path or str(
            Path(__file__).parent.parent / "data" / "indexed_images.json"
        )
        self.index = self._load_index()
    
    def _load_index(self) -> Dict:
        """Load indexed images database."""
        try:
            with open(self.index_path, 'r') as f:
                return json.load(f)
        except FileNotFoundError:
            logger.warning(f"Index not found at {self.index_path}")
            return {"images": []}
        except Exception as e:
            logger.error(f"Failed to load index: {e}")
            return {"images": []}
    
    def check_context(
        self,
        image_hash: str,
        claimed_date: Optional[str] = None,
        claimed_location: Optional[str] = None
    ) -> Dict:
        """Check if image is used out of context."""
        match = self._find_match(image_hash)
        
        if not match:
            return {
                "match_found": False,
                "is_out_of_context": False,
                "original_source": None,
                "original_date": None,
                "details": "No match found in indexed database"
            }
        
        is_out_of_context = False
        inconsistencies = []
        
        if claimed_date and match.get("date"):
            if claimed_date != match["date"]:
                if self._years_apart(claimed_date, match["date"]) > 1:
                    is_out_of_context = True
                    inconsistencies.append(
                        f"Date mismatch: claimed {claimed_date}, original {match['date']}"
                    )
        
        if claimed_location and match.get("location"):
            if claimed_location.lower() not in match["location"].lower():
                is_out_of_context = True
                inconsistencies.append(
                    f"Location mismatch: claimed {claimed_location}, original {match['location']}"
                )
        
        return {
            "match_found": True,
            "is_out_of_context": is_out_of_context,
            "original_source": match.get("source", "Unknown"),
            "original_date": match.get("date"),
            "original_location": match.get("location"),
            "original_description": match.get("description"),
            "inconsistencies": inconsistencies,
            "details": self._generate_details(match, inconsistencies)
        }
    
    def _find_match(self, image_hash: str) -> Optional[Dict]:
        """Find matching image in index."""
        for img in self.index.get("images", []):
            if self._hash_distance(image_hash, img.get("hash", "")) < 10:
                return img
        return None
    
    def _hash_distance(self, hash1: str, hash2: str) -> int:
        """Calculate Hamming distance between hashes."""
        if len(hash1) != len(hash2):
            return 64
        return sum(c1 != c2 for c1, c2 in zip(hash1, hash2))
    
    def _years_apart(self, date1: str, date2: str) -> int:
        """Calculate years between two dates."""
        try:
            year1 = int(date1[:4]) if date1 else 0
            year2 = int(date2[:4]) if date2 else 0
            return abs(year1 - year2)
        except (ValueError, IndexError):
            return 0
    
    def _generate_details(self, match: Dict, inconsistencies: List[str]) -> str:
        """Generate details string."""
        if inconsistencies:
            return (
                f"Image originally from {match.get('source', 'unknown source')} "
                f"({match.get('date', 'unknown date')}). "
                f"Issues: {'; '.join(inconsistencies)}"
            )
        return (
            f"Image matches record from {match.get('source', 'unknown source')} "
            f"({match.get('date', 'unknown date')})"
        )
    
    def add_to_index(self, image_data: Dict):
        """Add new image to index."""
        self.index.setdefault("images", []).append(image_data)
        try:
            with open(self.index_path, 'w') as f:
                json.dump(self.index, f, indent=2)
        except Exception as e:
            logger.error(f"Failed to update index: {e}")
