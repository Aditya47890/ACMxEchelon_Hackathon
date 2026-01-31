"""
Pydantic schemas for API request/response models.

Enhanced with batch processing, history, webhooks, and statistics.

Author: Misinformation Detection Team
Version: 2.0.0
"""

from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any


class AnalysisRequest(BaseModel):
    """Request model for analysis endpoint."""
    caption: str = Field(..., max_length=500, description="Caption or claim text")
    enable_defense: bool = Field(False, description="Enable adversarial defense")
    enable_metadata: bool = Field(True, description="Enable metadata analysis")
    enable_source_check: bool = Field(True, description="Enable source verification")
    detailed_mode: bool = Field(True, description="Include detailed analysis")


class ModalityScore(BaseModel):
    """Modality trust score."""
    modality: str
    score: float
    warning: bool = False


class AnalysisResponse(BaseModel):
    """Response model for analysis endpoint."""
    analysis_id: Optional[str] = Field(None, description="Unique analysis ID")
    verdict: str = Field(..., description="REAL, FAKE, or MISLEADING")
    confidence: float = Field(..., ge=0, le=1, description="Confidence score")
    explanation: str = Field(..., description="Detailed explanation")
    
    modality_scores: Dict[str, float] = Field(default_factory=dict)
    counterfactual: Optional[str] = None
    
    generated_caption: Optional[str] = None
    clip_score: Optional[float] = None
    ai_probability: Optional[float] = None
    deepfake_probability: Optional[float] = None
    
    # Enhanced fields
    metadata_analysis: Optional[Dict[str, Any]] = None
    source_verification: Optional[Dict[str, Any]] = None
    language_info: Optional[Dict[str, Any]] = None
    ensemble_used: bool = False
    
    processing_time: float = Field(..., description="Time in seconds")


class VideoAnalysisResponse(AnalysisResponse):
    """Response model for video analysis."""
    frame_count: int = 0
    frame_analysis: List[Dict] = Field(default_factory=list)


# Batch Processing
class BatchAnalysisRequest(BaseModel):
    """Request for batch analysis."""
    caption: str = Field(..., max_length=500, description="Common caption for all items")


class BatchItemResult(BaseModel):
    """Result for a single item in batch."""
    filename: str
    verdict: str
    confidence: float
    analysis_id: Optional[str] = None
    error: Optional[str] = None


class BatchAnalysisResponse(BaseModel):
    """Response for batch analysis."""
    items: List[BatchItemResult]
    summary: Dict[str, int]
    processing_time: float


# History
class HistoryRecord(BaseModel):
    """Single history record."""
    id: str
    timestamp: str
    media_type: str
    caption: str
    verdict: str
    confidence: float
    processing_time: Optional[float] = None


class HistoryResponse(BaseModel):
    """Response for history endpoint."""
    items: List[HistoryRecord]
    total: int
    limit: int
    offset: int


# Statistics
class StatisticsResponse(BaseModel):
    """Response for statistics endpoint."""
    period_days: int
    total_analyses: int
    by_verdict: Dict[str, int]
    by_media_type: Dict[str, int]
    average_confidence: float
    average_processing_time: float
    fake_rate: float


# Webhooks
class WebhookConfig(BaseModel):
    """Webhook configuration."""
    url: str = Field(..., description="Webhook URL")
    name: Optional[str] = Field(None, description="Friendly name")
    secret: Optional[str] = Field(None, description="HMAC secret for signing")


class WebhookTestResponse(BaseModel):
    """Response for webhook test."""
    success: bool
    status_code: Optional[int] = None
    message: str


# Health
class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    version: str
    models_loaded: bool
    features: Optional[Dict[str, bool]] = None


class ErrorResponse(BaseModel):
    """Error response model."""
    error: str
    detail: Optional[str] = None

