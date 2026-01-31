"""
Text Processing Pipeline.

Handles text normalization, tokenization, and entity extraction
for caption analysis.

Author: Misinformation Detection Team
Version: 1.0.0
"""

import re
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)


@dataclass
class TextEntity:
    """Represents an extracted entity from text."""
    text: str
    entity_type: str
    start: int
    end: int


@dataclass
class ProcessedText:
    """Container for processed text data."""
    original: str
    normalized: str
    tokens: List[str]
    entities: List[TextEntity]
    word_count: int
    char_count: int
    has_dates: bool
    has_locations: bool
    has_numbers: bool


class TextPipeline:
    """
    Pipeline for text preprocessing and analysis.
    
    Handles normalization, tokenization, and entity extraction
    for caption text analysis.
    
    Example:
        >>> pipeline = TextPipeline()
        >>> result = pipeline.process("Flooding in Paris, March 2024!")
        >>> print(result.entities)
    """
    
    # Common location patterns
    LOCATION_PATTERNS = [
        r'\b(?:New York|Los Angeles|Chicago|Houston|Phoenix|Philadelphia|'
        r'San Antonio|San Diego|Dallas|San Jose|Austin|London|Paris|Berlin|'
        r'Tokyo|Beijing|Shanghai|Mumbai|Delhi|Moscow|Sydney|Melbourne|'
        r'Toronto|Vancouver|Montreal|Dubai|Singapore|Hong Kong|Seoul|'
        r'Bangkok|Jakarta|Manila|Cairo|Lagos|Johannesburg|São Paulo|'
        r'Rio de Janeiro|Mexico City|Buenos Aires|Lima|Bogotá|'
        r'Florida|California|Texas|India|China|Japan|Russia|Brazil|'
        r'Germany|France|UK|Australia|Canada|Italy|Spain|Ukraine|'
        r'Israel|Palestine|Gaza|Iran|Iraq|Syria|Afghanistan)\b',
    ]
    
    # Date patterns
    DATE_PATTERNS = [
        r'\b\d{4}\b',  # Year
        r'\b(?:January|February|March|April|May|June|July|August|'
        r'September|October|November|December)\s+\d{1,2}(?:st|nd|rd|th)?(?:,?\s*\d{4})?\b',
        r'\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b',  # Date formats
        r'\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+\d{1,2}(?:,?\s*\d{4})?\b',
        r'\b(?:today|yesterday|last\s+week|last\s+month|last\s+year|'
        r'this\s+week|this\s+month|this\s+year|recently|just\s+now)\b',
    ]
    
    # Event patterns
    EVENT_PATTERNS = [
        r'\b(?:flood(?:ing)?|fire|earthquake|hurricane|tornado|tsunami|'
        r'protest|riot|demonstration|rally|march|explosion|attack|'
        r'shooting|crash|accident|disaster|emergency|breaking|'
        r'war|conflict|battle|bomb(?:ing)?)\b',
    ]
    
    # Sensational/clickbait patterns
    CLICKBAIT_PATTERNS = [
        r'\b(?:BREAKING|URGENT|SHOCK(?:ING)?|VIRAL|MUST\s+SEE|'
        r'YOU\s+WON\'?T\s+BELIEVE|INCREDIBLE|UNBELIEVABLE|AMAZING|'
        r'OMG|WOW|CRAZY|INSANE|EXPOSED|LEAKED|SECRET|HIDDEN|'
        r'THEY\s+DON\'?T\s+WANT\s+YOU\s+TO\s+KNOW)\b',
    ]
    
    def __init__(self, max_length: int = 500):
        """
        Initialize TextPipeline.
        
        Args:
            max_length: Maximum allowed caption length
        """
        self.max_length = max_length
    
    def process(self, text: str) -> ProcessedText:
        """
        Process text through the full pipeline.
        
        Args:
            text: Raw text input
            
        Returns:
            ProcessedText: Processed text data
            
        Example:
            >>> pipeline = TextPipeline()
            >>> result = pipeline.process("Breaking: Earthquake in Tokyo, 2024")
            >>> print(result.has_dates, result.has_locations)
            True True
        """
        # Truncate if too long
        original = text[:self.max_length] if text else ""
        
        # Normalize
        normalized = self.normalize(original)
        
        # Tokenize
        tokens = self.tokenize(normalized)
        
        # Extract entities
        entities = self.extract_entities(original)
        
        # Check for specific content types
        has_dates = any(e.entity_type == "DATE" for e in entities)
        has_locations = any(e.entity_type == "LOCATION" for e in entities)
        has_numbers = bool(re.search(r'\d+', original))
        
        return ProcessedText(
            original=original,
            normalized=normalized,
            tokens=tokens,
            entities=entities,
            word_count=len(tokens),
            char_count=len(original),
            has_dates=has_dates,
            has_locations=has_locations,
            has_numbers=has_numbers
        )
    
    def normalize(self, text: str) -> str:
        """
        Normalize text for analysis.
        
        Args:
            text: Raw text
            
        Returns:
            str: Normalized text
        """
        if not text:
            return ""
        
        # Convert to lowercase
        normalized = text.lower()
        
        # Remove excessive whitespace
        normalized = re.sub(r'\s+', ' ', normalized)
        
        # Remove special characters but keep basic punctuation
        normalized = re.sub(r'[^\w\s.,!?\'"-]', '', normalized)
        
        # Strip leading/trailing whitespace
        normalized = normalized.strip()
        
        return normalized
    
    def tokenize(self, text: str) -> List[str]:
        """
        Tokenize text into words.
        
        Args:
            text: Text to tokenize
            
        Returns:
            List[str]: List of tokens
        """
        if not text:
            return []
        
        # Simple word tokenization
        tokens = re.findall(r'\b\w+\b', text.lower())
        
        return tokens
    
    def extract_entities(self, text: str) -> List[TextEntity]:
        """
        Extract named entities from text.
        
        Args:
            text: Text to analyze
            
        Returns:
            List[TextEntity]: Extracted entities
        """
        entities = []
        
        if not text:
            return entities
        
        # Extract dates
        for pattern in self.DATE_PATTERNS:
            for match in re.finditer(pattern, text, re.IGNORECASE):
                entities.append(TextEntity(
                    text=match.group(),
                    entity_type="DATE",
                    start=match.start(),
                    end=match.end()
                ))
        
        # Extract locations
        for pattern in self.LOCATION_PATTERNS:
            for match in re.finditer(pattern, text, re.IGNORECASE):
                entities.append(TextEntity(
                    text=match.group(),
                    entity_type="LOCATION",
                    start=match.start(),
                    end=match.end()
                ))
        
        # Extract events
        for pattern in self.EVENT_PATTERNS:
            for match in re.finditer(pattern, text, re.IGNORECASE):
                entities.append(TextEntity(
                    text=match.group(),
                    entity_type="EVENT",
                    start=match.start(),
                    end=match.end()
                ))
        
        # Remove duplicates
        seen = set()
        unique_entities = []
        for entity in entities:
            key = (entity.text.lower(), entity.entity_type)
            if key not in seen:
                seen.add(key)
                unique_entities.append(entity)
        
        return unique_entities
    
    def analyze_credibility_signals(self, text: str) -> Dict:
        """
        Analyze text for credibility signals.
        
        Args:
            text: Text to analyze
            
        Returns:
            dict: Credibility analysis results
        """
        signals = {
            "has_clickbait": False,
            "clickbait_phrases": [],
            "uppercase_ratio": 0.0,
            "exclamation_count": 0,
            "question_count": 0,
            "credibility_score": 1.0
        }
        
        if not text:
            return signals
        
        # Check for clickbait patterns
        for pattern in self.CLICKBAIT_PATTERNS:
            matches = re.findall(pattern, text, re.IGNORECASE)
            if matches:
                signals["has_clickbait"] = True
                signals["clickbait_phrases"].extend(matches)
        
        # Calculate uppercase ratio
        letters = [c for c in text if c.isalpha()]
        if letters:
            uppercase = sum(1 for c in letters if c.isupper())
            signals["uppercase_ratio"] = uppercase / len(letters)
        
        # Count punctuation
        signals["exclamation_count"] = text.count('!')
        signals["question_count"] = text.count('?')
        
        # Calculate credibility score (lower = less credible)
        score = 1.0
        if signals["has_clickbait"]:
            score -= 0.3
        if signals["uppercase_ratio"] > 0.5:
            score -= 0.2
        if signals["exclamation_count"] > 3:
            score -= 0.1
        
        signals["credibility_score"] = max(0.0, score)
        
        return signals
    
    def extract_claims(self, text: str) -> List[Dict]:
        """
        Extract potential claims from text.
        
        Args:
            text: Text to analyze
            
        Returns:
            List[Dict]: Extracted claims with metadata
        """
        claims = []
        
        if not text:
            return claims
        
        processed = self.process(text)
        
        # If text contains dates and locations, it's likely making a specific claim
        if processed.has_dates and processed.has_locations:
            date_entities = [e for e in processed.entities if e.entity_type == "DATE"]
            location_entities = [e for e in processed.entities if e.entity_type == "LOCATION"]
            
            claims.append({
                "type": "temporal_location_claim",
                "dates": [e.text for e in date_entities],
                "locations": [e.text for e in location_entities],
                "full_text": text,
                "verifiable": True
            })
        
        # Check for event claims
        event_entities = [e for e in processed.entities if e.entity_type == "EVENT"]
        if event_entities:
            claims.append({
                "type": "event_claim",
                "events": [e.text for e in event_entities],
                "full_text": text,
                "verifiable": True
            })
        
        return claims
    
    def compare_texts(
        self,
        text1: str,
        text2: str
    ) -> Dict:
        """
        Compare two texts for similarity.
        
        Args:
            text1: First text
            text2: Second text
            
        Returns:
            dict: Comparison results
        """
        tokens1 = set(self.tokenize(text1))
        tokens2 = set(self.tokenize(text2))
        
        if not tokens1 or not tokens2:
            return {
                "jaccard_similarity": 0.0,
                "common_words": [],
                "unique_to_first": list(tokens1),
                "unique_to_second": list(tokens2)
            }
        
        intersection = tokens1.intersection(tokens2)
        union = tokens1.union(tokens2)
        
        jaccard = len(intersection) / len(union) if union else 0.0
        
        return {
            "jaccard_similarity": jaccard,
            "common_words": list(intersection),
            "unique_to_first": list(tokens1 - tokens2),
            "unique_to_second": list(tokens2 - tokens1)
        }
    
    def __repr__(self) -> str:
        return f"TextPipeline(max_length={self.max_length})"
