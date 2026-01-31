"""
Multi-language support for misinformation detection.

Provides language detection and translation capabilities
for analyzing content in multiple languages.

Author: Misinformation Detection Team
Version: 1.0.0
"""

import os
import logging
from typing import Dict, Optional, List, Tuple
from dataclasses import dataclass

logger = logging.getLogger(__name__)

# Try to import language detection libraries
try:
    from langdetect import detect, detect_langs, LangDetectException
    LANGDETECT_AVAILABLE = True
except ImportError:
    LANGDETECT_AVAILABLE = False
    logger.warning("langdetect not available, install with: pip install langdetect")

# Try to import translation library
try:
    from deep_translator import GoogleTranslator
    TRANSLATOR_AVAILABLE = True
except ImportError:
    TRANSLATOR_AVAILABLE = False
    logger.warning("deep_translator not available, install with: pip install deep-translator")


# Supported languages with their codes and names
SUPPORTED_LANGUAGES = {
    "en": "English",
    "es": "Spanish",
    "fr": "French",
    "de": "German",
    "it": "Italian",
    "pt": "Portuguese",
    "ru": "Russian",
    "zh-cn": "Chinese (Simplified)",
    "zh-tw": "Chinese (Traditional)",
    "ja": "Japanese",
    "ko": "Korean",
    "ar": "Arabic",
    "hi": "Hindi",
    "bn": "Bengali",
    "ur": "Urdu",
    "tr": "Turkish",
    "vi": "Vietnamese",
    "th": "Thai",
    "id": "Indonesian",
    "ms": "Malay",
    "nl": "Dutch",
    "pl": "Polish",
    "uk": "Ukrainian",
    "cs": "Czech",
    "sv": "Swedish",
    "da": "Danish",
    "fi": "Finnish",
    "no": "Norwegian",
    "el": "Greek",
    "he": "Hebrew",
    "fa": "Persian",
    "ta": "Tamil",
    "te": "Telugu"
}


@dataclass
class LanguageDetectionResult:
    """Result of language detection."""
    detected_language: str
    language_name: str
    confidence: float
    alternatives: List[Tuple[str, float]]
    is_supported: bool


@dataclass
class TranslationResult:
    """Result of translation."""
    original_text: str
    translated_text: str
    source_language: str
    target_language: str
    success: bool
    error: Optional[str] = None


class LanguageSupport:
    """
    Multi-language support for content analysis.
    
    Provides:
    - Language detection
    - Text translation
    - Multilingual fact-checking support
    """
    
    def __init__(self, default_target_language: str = "en"):
        """
        Initialize language support.
        
        Args:
            default_target_language: Default language for translation
        """
        self.default_target = default_target_language
        self._translation_cache: Dict[str, str] = {}
        
        logger.info(f"LanguageSupport initialized (target: {default_target_language})")
        logger.info(f"Language detection: {'available' if LANGDETECT_AVAILABLE else 'not available'}")
        logger.info(f"Translation: {'available' if TRANSLATOR_AVAILABLE else 'not available'}")
    
    def detect_language(self, text: str) -> LanguageDetectionResult:
        """
        Detect the language of input text.
        
        Args:
            text: Text to analyze
            
        Returns:
            LanguageDetectionResult with detection details
        """
        if not text or len(text.strip()) < 3:
            return LanguageDetectionResult(
                detected_language="unknown",
                language_name="Unknown",
                confidence=0.0,
                alternatives=[],
                is_supported=False
            )
        
        if not LANGDETECT_AVAILABLE:
            # Fallback: assume English
            return LanguageDetectionResult(
                detected_language="en",
                language_name="English (assumed)",
                confidence=0.5,
                alternatives=[],
                is_supported=True
            )
        
        try:
            # Detect primary language
            detected = detect(text)
            
            # Get alternatives with probabilities
            alternatives = []
            try:
                lang_probs = detect_langs(text)
                for lang_prob in lang_probs[:3]:
                    alternatives.append((lang_prob.lang, lang_prob.prob))
            except:
                pass
            
            # Get confidence from alternatives
            confidence = alternatives[0][1] if alternatives else 0.8
            
            # Get language name
            lang_name = SUPPORTED_LANGUAGES.get(detected, detected.upper())
            is_supported = detected in SUPPORTED_LANGUAGES
            
            return LanguageDetectionResult(
                detected_language=detected,
                language_name=lang_name,
                confidence=confidence,
                alternatives=alternatives,
                is_supported=is_supported
            )
            
        except LangDetectException as e:
            logger.warning(f"Language detection failed: {e}")
            return LanguageDetectionResult(
                detected_language="unknown",
                language_name="Unknown",
                confidence=0.0,
                alternatives=[],
                is_supported=False
            )
    
    def translate(
        self,
        text: str,
        target_language: Optional[str] = None,
        source_language: Optional[str] = None
    ) -> TranslationResult:
        """
        Translate text to target language.
        
        Args:
            text: Text to translate
            target_language: Target language code (default: en)
            source_language: Source language (auto-detect if None)
            
        Returns:
            TranslationResult with translation details
        """
        target = target_language or self.default_target
        
        # Check cache
        cache_key = f"{text[:100]}_{source_language or 'auto'}_{target}"
        if cache_key in self._translation_cache:
            return TranslationResult(
                original_text=text,
                translated_text=self._translation_cache[cache_key],
                source_language=source_language or "auto",
                target_language=target,
                success=True
            )
        
        # If text is already in target language, skip translation
        if source_language == target:
            return TranslationResult(
                original_text=text,
                translated_text=text,
                source_language=source_language,
                target_language=target,
                success=True
            )
        
        if not TRANSLATOR_AVAILABLE:
            return TranslationResult(
                original_text=text,
                translated_text=text,
                source_language=source_language or "unknown",
                target_language=target,
                success=False,
                error="Translation not available. Install deep-translator."
            )
        
        try:
            # Detect source language if not provided
            if not source_language:
                detection = self.detect_language(text)
                source_language = detection.detected_language
            
            # Skip if already in target language
            if source_language == target:
                return TranslationResult(
                    original_text=text,
                    translated_text=text,
                    source_language=source_language,
                    target_language=target,
                    success=True
                )
            
            # Translate
            translator = GoogleTranslator(source=source_language, target=target)
            translated = translator.translate(text)
            
            # Cache result
            self._translation_cache[cache_key] = translated
            
            return TranslationResult(
                original_text=text,
                translated_text=translated,
                source_language=source_language,
                target_language=target,
                success=True
            )
            
        except Exception as e:
            logger.error(f"Translation failed: {e}")
            return TranslationResult(
                original_text=text,
                translated_text=text,
                source_language=source_language or "unknown",
                target_language=target,
                success=False,
                error=str(e)
            )
    
    def translate_for_analysis(
        self,
        text: str
    ) -> Tuple[str, Dict]:
        """
        Translate text to English for analysis.
        
        Args:
            text: Input text in any language
            
        Returns:
            Tuple of (translated_text, language_info)
        """
        # Detect language
        detection = self.detect_language(text)
        
        language_info = {
            "original_language": detection.detected_language,
            "language_name": detection.language_name,
            "detection_confidence": detection.confidence,
            "was_translated": False
        }
        
        # If not English, translate
        if detection.detected_language != "en" and detection.detected_language != "unknown":
            translation = self.translate(
                text,
                target_language="en",
                source_language=detection.detected_language
            )
            
            if translation.success:
                language_info["was_translated"] = True
                language_info["original_text"] = text
                return translation.translated_text, language_info
        
        return text, language_info
    
    def generate_multilingual_explanation(
        self,
        explanation: str,
        target_language: str
    ) -> str:
        """
        Translate explanation to user's language.
        
        Args:
            explanation: English explanation
            target_language: Target language code
            
        Returns:
            Translated explanation
        """
        if target_language == "en":
            return explanation
        
        result = self.translate(
            explanation,
            target_language=target_language,
            source_language="en"
        )
        
        return result.translated_text if result.success else explanation
    
    def get_supported_languages(self) -> Dict[str, str]:
        """Get dictionary of supported languages."""
        return SUPPORTED_LANGUAGES.copy()
    
    def is_supported(self, language_code: str) -> bool:
        """Check if a language is supported."""
        return language_code.lower() in SUPPORTED_LANGUAGES
    
    def clear_cache(self):
        """Clear translation cache."""
        self._translation_cache.clear()
        logger.info("Translation cache cleared")


# Singleton instance
_language_support: Optional[LanguageSupport] = None


def get_language_support() -> LanguageSupport:
    """Get singleton language support instance."""
    global _language_support
    if _language_support is None:
        _language_support = LanguageSupport()
    return _language_support
