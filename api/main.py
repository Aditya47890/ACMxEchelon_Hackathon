"""
FastAPI REST API for Multi-Modal Misinformation Detection.

Enhanced with batch processing, history, webhooks, and multi-language support.

Author: Misinformation Detection Team
Version: 2.0.0
"""

import time
import io
from typing import Optional, List
from fastapi import FastAPI, File, UploadFile, Form, HTTPException, Query, Body
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from PIL import Image
import logging

from .schemas import (
    AnalysisResponse, VideoAnalysisResponse,
    HealthResponse, ErrorResponse,
    BatchAnalysisRequest, BatchAnalysisResponse, BatchItemResult,
    HistoryResponse, HistoryRecord,
    WebhookConfig, WebhookTestResponse,
    StatisticsResponse
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="TruthGuard - Misinformation Detection API",
    description="Enhanced API for detecting misinformation in images, videos, and text with batch processing, history, and webhooks",
    version="2.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)

reasoning_engine = None


def get_engine():
    """Get or initialize reasoning engine with ensemble models."""
    global reasoning_engine
    if reasoning_engine is None:
        from core.reasoning import ReasoningEngine
        reasoning_engine = ReasoningEngine(use_ensemble=True, enable_history=True)
        reasoning_engine.initialize()
    return reasoning_engine


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy",
        version="2.0.0",
        models_loaded=reasoning_engine is not None,
        features={
            "ensemble": True,
            "metadata_analysis": True,
            "source_verification": True,
            "batch_processing": True,
            "history": True,
            "webhooks": True,
            "multi_language": True
        }
    )


@app.post("/analyze/image", response_model=AnalysisResponse)
async def analyze_image(
    image: UploadFile = File(..., description="Image file"),
    caption: str = Form(..., max_length=500),
    enable_defense: bool = Form(False),
    enable_metadata: bool = Form(True),
    enable_source_check: bool = Form(True)
):
    """Analyze an image with caption for misinformation."""
    start_time = time.time()
    
    try:
        image_data = await image.read()
        pil_image = Image.open(io.BytesIO(image_data)).convert("RGB")
        
        engine = get_engine()
        result = engine.analyze_image(
            pil_image, caption, enable_defense,
            enable_metadata=enable_metadata,
            enable_source_check=enable_source_check
        )
        
        return AnalysisResponse(
            analysis_id=result.analysis_id,
            verdict=result.verdict,
            confidence=result.confidence,
            explanation=result.explanation,
            modality_scores=result.modality_scores,
            counterfactual=result.counterfactual,
            generated_caption=result.evidence.get("generated_caption"),
            clip_score=result.evidence.get("clip_score"),
            ai_probability=result.evidence.get("ai_score"),
            metadata_analysis=result.metadata_analysis,
            source_verification=result.source_verification,
            language_info=result.language_info,
            ensemble_used=result.evidence.get("ensemble_used", False),
            processing_time=time.time() - start_time
        )
    except Exception as e:
        logger.error(f"Analysis error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/analyze/video", response_model=VideoAnalysisResponse)
async def analyze_video(
    video: UploadFile = File(..., description="Video file"),
    caption: str = Form(..., max_length=500),
    enable_defense: bool = Form(False)
):
    """Analyze a video with caption for misinformation."""
    start_time = time.time()
    
    try:
        from pipelines import VideoPipeline
        
        video_data = await video.read()
        pipeline = VideoPipeline()
        processed = pipeline.process(video_data)
        
        if not processed.is_valid:
            raise HTTPException(status_code=400, detail=processed.error_message)
        
        frames = [f.image for f in processed.frames]
        
        engine = get_engine()
        result = engine.analyze_video(frames, caption, enable_defense)
        
        return VideoAnalysisResponse(
            analysis_id=result.analysis_id,
            verdict=result.verdict,
            confidence=result.confidence,
            explanation=result.explanation,
            modality_scores=result.modality_scores,
            counterfactual=result.counterfactual,
            generated_caption=result.evidence.get("generated_caption"),
            clip_score=result.evidence.get("clip_score"),
            ai_probability=result.evidence.get("ai_score"),
            deepfake_probability=result.evidence.get("deepfake_score"),
            frame_count=len(frames),
            frame_analysis=result.frame_analysis or [],
            language_info=result.language_info,
            processing_time=time.time() - start_time
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Video analysis error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/analyze/batch", response_model=BatchAnalysisResponse)
async def analyze_batch(
    images: List[UploadFile] = File(..., description="Multiple image files"),
    caption: str = Form(..., max_length=500)
):
    """Analyze multiple images in batch."""
    start_time = time.time()
    
    try:
        engine = get_engine()
        items = []
        
        for img_file in images:
            image_data = await img_file.read()
            pil_image = Image.open(io.BytesIO(image_data)).convert("RGB")
            items.append({
                "image": pil_image,
                "caption": caption,
                "filename": img_file.filename
            })
        
        results = engine.analyze_batch(items)
        
        response_items = []
        for item, result in zip(items, results):
            response_items.append(BatchItemResult(
                filename=item.get("filename", "unknown"),
                verdict=result.verdict,
                confidence=result.confidence,
                analysis_id=result.analysis_id
            ))
        
        # Summary
        verdicts = [r.verdict for r in results]
        summary = {
            "total": len(results),
            "real": sum(1 for v in verdicts if v == "REAL"),
            "fake": sum(1 for v in verdicts if v == "FAKE"),
            "misleading": sum(1 for v in verdicts if v == "MISLEADING")
        }
        
        return BatchAnalysisResponse(
            items=response_items,
            summary=summary,
            processing_time=time.time() - start_time
        )
    except Exception as e:
        logger.error(f"Batch analysis error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/history", response_model=HistoryResponse)
async def get_history(
    limit: int = Query(50, le=100, ge=1),
    offset: int = Query(0, ge=0),
    verdict: Optional[str] = Query(None, regex="^(REAL|FAKE|MISLEADING)$"),
    media_type: Optional[str] = Query(None, regex="^(image|video)$"),
    search: Optional[str] = Query(None, max_length=100)
):
    """Get analysis history with optional filters."""
    try:
        from utils.database import get_database
        db = get_database()
        
        filters = {}
        if verdict:
            filters['verdict_filter'] = verdict
        if media_type:
            filters['media_type_filter'] = media_type
        if search:
            filters['search_query'] = search
        
        records = db.get_history(limit=limit, offset=offset, **filters)
        
        items = [
            HistoryRecord(
                id=r.id,
                timestamp=r.timestamp,
                media_type=r.media_type,
                caption=r.caption[:100],
                verdict=r.verdict,
                confidence=r.confidence,
                processing_time=r.processing_time
            )
            for r in records
        ]
        
        return HistoryResponse(
            items=items,
            total=len(items),
            limit=limit,
            offset=offset
        )
    except Exception as e:
        logger.error(f"History error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/history/{analysis_id}")
async def get_analysis_detail(analysis_id: str):
    """Get details of a specific analysis."""
    try:
        from utils.database import get_database
        db = get_database()
        
        record = db.get_analysis(analysis_id)
        if not record:
            raise HTTPException(status_code=404, detail="Analysis not found")
        
        return {
            "id": record.id,
            "timestamp": record.timestamp,
            "media_type": record.media_type,
            "caption": record.caption,
            "verdict": record.verdict,
            "confidence": record.confidence,
            "explanation": record.explanation,
            "evidence": record.evidence,
            "modality_scores": record.modality_scores,
            "processing_time": record.processing_time,
            "language": record.language
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Analysis detail error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/history/{analysis_id}")
async def delete_analysis(analysis_id: str):
    """Delete a specific analysis from history."""
    try:
        from utils.database import get_database
        db = get_database()
        
        deleted = db.delete_analysis(analysis_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="Analysis not found")
        
        return {"message": "Analysis deleted", "id": analysis_id}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Delete error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/statistics", response_model=StatisticsResponse)
async def get_statistics(days: int = Query(30, le=365, ge=1)):
    """Get analysis statistics."""
    try:
        from utils.database import get_database
        db = get_database()
        
        stats = db.get_statistics(days=days)
        
        return StatisticsResponse(
            period_days=stats.get("period_days", days),
            total_analyses=stats.get("total_analyses", 0),
            by_verdict=stats.get("by_verdict", {}),
            by_media_type=stats.get("by_media_type", {}),
            average_confidence=stats.get("average_confidence", 0),
            average_processing_time=stats.get("average_processing_time", 0),
            fake_rate=stats.get("fake_rate", 0)
        )
    except Exception as e:
        logger.error(f"Statistics error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/webhooks/add")
async def add_webhook(config: WebhookConfig):
    """Add a new webhook endpoint."""
    try:
        from utils.webhooks import get_webhook_manager, WebhookConfig as WHConfig
        
        wm = get_webhook_manager()
        wm.add_webhook(WHConfig(
            url=config.url,
            name=config.name or "API Webhook",
            secret=config.secret
        ))
        
        return {"message": "Webhook added", "url": config.url}
    except Exception as e:
        logger.error(f"Webhook add error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/webhooks/test", response_model=WebhookTestResponse)
async def test_webhook(url: str = Body(..., embed=True)):
    """Test a webhook endpoint."""
    try:
        from utils.webhooks import get_webhook_manager
        
        wm = get_webhook_manager()
        result = wm.test_webhook(url)
        
        return WebhookTestResponse(
            success=result.get("success", False),
            status_code=result.get("status_code"),
            message=result.get("message", "")
        )
    except Exception as e:
        logger.error(f"Webhook test error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/webhooks")
async def list_webhooks():
    """List all configured webhooks."""
    try:
        from utils.webhooks import get_webhook_manager
        
        wm = get_webhook_manager()
        return {"webhooks": wm.get_webhooks()}
    except Exception as e:
        logger.error(f"Webhook list error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/languages")
async def list_languages():
    """List supported languages."""
    try:
        from utils.language_support import get_language_support
        
        ls = get_language_support()
        return {"languages": ls.get_supported_languages()}
    except Exception as e:
        logger.error(f"Language list error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "name": "TruthGuard - Misinformation Detection API",
        "version": "2.0.0",
        "docs": "/docs",
        "features": [
            "Ensemble AI Detection",
            "Metadata Analysis",
            "Source Verification",
            "Batch Processing",
            "History Dashboard",
            "Webhook Notifications",
            "Multi-language Support"
        ]
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

