"""
Configuration Settings for Multi-Modal Misinformation Detection System.

This module contains all configuration parameters, thresholds, and paths
used throughout the application.

Author: Misinformation Detection Team
Version: 1.0.0
"""

import os
from pathlib import Path
from typing import Optional
from functools import lru_cache
from pydantic import BaseModel
from dotenv import load_dotenv

# Load environment variables
load_dotenv()


class ModelConfig(BaseModel):
    """Configuration for ML models."""
    
    # Image Captioning - BLIP
    blip_model_name: str = "Salesforce/blip-image-captioning-base"
    blip_max_length: int = 50
    blip_num_beams: int = 4
    
    # Cross-Modal Consistency - CLIP
    clip_model_name: str = "openai/clip-vit-base-patch32"
    clip_similarity_threshold_low: float = 0.15  # Strong mismatch
    clip_similarity_threshold_mid: float = 0.25  # Moderate mismatch
    
    # AI Image Detection - Ensemble Models
    ai_detector_model_name: str = "Organika/sdxl-detector"
    swinv2_model_name: str = "microsoft/swinv2-base-patch4-window12-192-22k"
    vit_model_name: str = "google/vit-base-patch16-224"
    ai_detection_threshold: float = 0.70  # 70% = AI-generated
    
    # Ensemble weights
    ensemble_weights: dict = {
        "sdxl": 0.4,
        "swinv2": 0.35,
        "vit": 0.25
    }
    
    # Deepfake Detection
    deepfake_threshold: float = 0.60  # 60% = deepfake
    
    # Text AI Detection
    text_detector_model_name: str = "Hello-SimpleAI/chatgpt-detector-roberta"
    text_ai_threshold: float = 0.70
    
    # Caption Similarity
    caption_similarity_threshold: float = 0.30


class ProcessingConfig(BaseModel):
    """Configuration for media processing."""
    
    # Image Processing
    max_image_size_mb: int = 10
    target_image_size: tuple = (512, 512)
    supported_image_formats: list = ["jpg", "jpeg", "png", "webp", "bmp", "gif"]
    
    # Video Processing
    max_video_duration_seconds: int = 60
    frame_extraction_interval: float = 2.0  # Extract 1 frame every 2 seconds
    max_frames_per_video: int = 15
    supported_video_formats: list = ["mp4", "avi", "mov", "mkv", "webm"]
    
    # Text Processing
    max_caption_length: int = 500


class AdversarialConfig(BaseModel):
    """Configuration for adversarial defense."""
    
    # Gaussian blur radius for defense
    blur_radius_low: float = 0.5
    blur_radius_medium: float = 1.0
    blur_radius_high: float = 1.5
    
    # Bilateral filter parameters
    bilateral_d: int = 9
    bilateral_sigma_color: int = 75
    bilateral_sigma_space: int = 75
    
    # JPEG compression quality for attack simulation
    jpeg_quality_attack: int = 30
    
    # Gaussian noise std for attack simulation
    noise_std_attack: int = 25


class EvaluationConfig(BaseModel):
    """Configuration for evaluation."""
    
    test_samples_count: int = 30
    indexed_images_count: int = 50
    
    # Robustness testing noise levels
    noise_levels: list = [0, 10, 20, 30, 40]
    
    # Explanation quality metrics
    min_explanation_words: int = 300


class ExternalAPIConfig(BaseModel):
    """Configuration for external APIs."""
    
    # Google Fact Check API
    google_factcheck_api_key: str = os.getenv("GOOGLE_FACTCHECK_API_KEY", "")
    google_factcheck_enabled: bool = True
    
    # ClaimBuster API
    claimbuster_api_key: str = os.getenv("CLAIMBUSTER_API_KEY", "")
    claimbuster_enabled: bool = True
    claimbuster_threshold: float = 0.5  # Minimum claim worthiness


class WebhookConfig(BaseModel):
    """Configuration for webhook notifications."""
    
    webhook_url: Optional[str] = os.getenv("WEBHOOK_URL")
    webhook_secret: Optional[str] = os.getenv("WEBHOOK_SECRET")
    retry_count: int = 3
    timeout: int = 10
    enabled: bool = True


class HistoryConfig(BaseModel):
    """Configuration for history storage."""
    
    database_path: Path = Path(__file__).parent.parent / "data" / "analysis_history.db"
    max_records: int = 10000
    auto_cleanup_days: int = 365
    export_formats: list = ["json", "csv"]


class UIConfig(BaseModel):
    """Configuration for Streamlit UI - GREEN THEME."""
    
    page_title: str = "🛡️ TruthGuard - Misinformation Detector"
    page_icon: str = "🛡️"
    layout: str = "wide"
    
    # Color scheme - GREEN THEME
    primary_color: str = "#10b981"
    secondary_color: str = "#059669"
    accent_color: str = "#34d399"
    success_color: str = "#10b981"
    warning_color: str = "#f59e0b"
    danger_color: str = "#ef4444"
    
    # Verdict colors
    real_color: str = "#10b981"
    fake_color: str = "#ef4444"
    misleading_color: str = "#f59e0b"
    
    # Background gradient
    bg_gradient_start: str = "#0a1628"
    bg_gradient_mid: str = "#0d2818"
    bg_gradient_end: str = "#0a1f14"


class Settings(BaseModel):
    """Main settings class combining all configurations."""
    
    # Base paths
    base_dir: Path = Path(__file__).parent.parent
    data_dir: Path = Path(__file__).parent.parent / "data"
    model_cache_dir: Path = Path(__file__).parent.parent / "model_cache"
    logs_dir: Path = Path(__file__).parent.parent / "logs"
    
    # API Keys
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "")
    hf_token: str = os.getenv("HF_TOKEN", "")
    google_factcheck_api_key: str = os.getenv("GOOGLE_FACTCHECK_API_KEY", "")
    claimbuster_api_key: str = os.getenv("CLAIMBUSTER_API_KEY", "")
    
    # Device configuration
    use_gpu: bool = os.getenv("USE_GPU", "true").lower() == "true"
    use_ensemble: bool = os.getenv("USE_ENSEMBLE", "true").lower() == "true"
    
    # Sub-configurations
    model: ModelConfig = ModelConfig()
    processing: ProcessingConfig = ProcessingConfig()
    adversarial: AdversarialConfig = AdversarialConfig()
    evaluation: EvaluationConfig = EvaluationConfig()
    external_api: ExternalAPIConfig = ExternalAPIConfig()
    webhook: WebhookConfig = WebhookConfig()
    history: HistoryConfig = HistoryConfig()
    ui: UIConfig = UIConfig()
    
    # API Configuration
    api_host: str = os.getenv("API_HOST", "0.0.0.0")
    api_port: int = int(os.getenv("API_PORT", "8000"))
    
    # Logging
    log_level: str = os.getenv("LOG_LEVEL", "INFO")
    
    # Feature flags
    enable_metadata_analysis: bool = True
    enable_source_verification: bool = True
    enable_language_support: bool = True
    enable_history: bool = True
    enable_webhooks: bool = True
    
    class Config:
        arbitrary_types_allowed = True


@lru_cache()
def get_settings() -> Settings:
    """
    Get cached settings instance.
    
    Returns:
        Settings: Application settings
        
    Example:
        >>> settings = get_settings()
        >>> print(settings.model.clip_model_name)
        'openai/clip-vit-base-patch32'
    """
    settings = Settings()
    
    # Create directories if they don't exist
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    settings.model_cache_dir.mkdir(parents=True, exist_ok=True)
    settings.logs_dir.mkdir(parents=True, exist_ok=True)
    
    return settings


# Verdict types
class VerdictType:
    """Enum-like class for verdict types."""
    REAL = "REAL"
    FAKE = "FAKE"
    MISLEADING = "MISLEADING"


# Confidence levels
class ConfidenceLevel:
    """Enum-like class for confidence levels."""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    
    @staticmethod
    def from_score(score: float) -> str:
        """Convert score to confidence level."""
        if score >= 0.8:
            return ConfidenceLevel.HIGH
        elif score >= 0.5:
            return ConfidenceLevel.MEDIUM
        return ConfidenceLevel.LOW
