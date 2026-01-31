"""
Webhook notification system for analysis completion alerts.

Sends POST requests to configured endpoints when analysis completes.

Author: Misinformation Detection Team
Version: 1.0.0
"""

import os
import json
import logging
import asyncio
from typing import Dict, List, Optional, Any
from datetime import datetime
from dataclasses import dataclass, asdict
import hashlib
import hmac
import threading
from concurrent.futures import ThreadPoolExecutor

try:
    import aiohttp
    ASYNC_AVAILABLE = True
except ImportError:
    ASYNC_AVAILABLE = False
    import requests

logger = logging.getLogger(__name__)


@dataclass
class WebhookConfig:
    """Webhook configuration."""
    url: str
    name: str = "Default Webhook"
    enabled: bool = True
    secret: Optional[str] = None
    retry_count: int = 3
    timeout: int = 10


@dataclass
class WebhookPayload:
    """Standard webhook payload."""
    event_type: str
    timestamp: str
    analysis_id: str
    verdict: str
    confidence: float
    media_type: str
    caption: str
    explanation: str
    modality_scores: Dict[str, float]
    processing_time: float
    metadata: Optional[Dict] = None


class WebhookManager:
    """
    Manager for webhook notifications.
    
    Sends HTTP POST requests to configured endpoints
    when analysis completes.
    """
    
    def __init__(self):
        """Initialize webhook manager."""
        self.webhooks: List[WebhookConfig] = []
        self._executor = ThreadPoolExecutor(max_workers=4)
        self._load_webhooks()
        logger.info("WebhookManager initialized")
    
    def _load_webhooks(self):
        """Load webhooks from environment or config."""
        # Load from environment
        webhook_url = os.getenv("WEBHOOK_URL")
        if webhook_url:
            self.add_webhook(WebhookConfig(
                url=webhook_url,
                name="Environment Webhook",
                secret=os.getenv("WEBHOOK_SECRET")
            ))
        
        # Multiple webhooks support
        for i in range(1, 6):
            url = os.getenv(f"WEBHOOK_URL_{i}")
            if url:
                self.add_webhook(WebhookConfig(
                    url=url,
                    name=f"Webhook {i}",
                    secret=os.getenv(f"WEBHOOK_SECRET_{i}")
                ))
    
    def add_webhook(self, config: WebhookConfig) -> None:
        """Add a webhook configuration."""
        self.webhooks.append(config)
        logger.info(f"Added webhook: {config.name} -> {config.url}")
    
    def remove_webhook(self, url: str) -> bool:
        """Remove a webhook by URL."""
        initial_len = len(self.webhooks)
        self.webhooks = [w for w in self.webhooks if w.url != url]
        removed = len(self.webhooks) < initial_len
        if removed:
            logger.info(f"Removed webhook: {url}")
        return removed
    
    def get_webhooks(self) -> List[Dict]:
        """Get all configured webhooks."""
        return [asdict(w) for w in self.webhooks]
    
    def send_analysis_notification(
        self,
        analysis_id: str,
        verdict: str,
        confidence: float,
        media_type: str,
        caption: str,
        explanation: str,
        modality_scores: Dict[str, float],
        processing_time: float,
        metadata: Optional[Dict] = None,
        async_send: bool = True
    ) -> None:
        """
        Send analysis completion notification to all webhooks.
        
        Args:
            analysis_id: Unique analysis ID
            verdict: Analysis verdict (REAL/FAKE/MISLEADING)
            confidence: Confidence score
            media_type: Type of media analyzed
            caption: Input caption
            explanation: Generated explanation
            modality_scores: Per-modality trust scores
            processing_time: Time taken for analysis
            metadata: Additional metadata
            async_send: Whether to send asynchronously
        """
        payload = WebhookPayload(
            event_type="analysis.completed",
            timestamp=datetime.now().isoformat(),
            analysis_id=analysis_id,
            verdict=verdict,
            confidence=confidence,
            media_type=media_type,
            caption=caption,
            explanation=explanation,
            modality_scores=modality_scores,
            processing_time=processing_time,
            metadata=metadata
        )
        
        if async_send:
            self._executor.submit(self._send_to_all_webhooks, payload)
        else:
            self._send_to_all_webhooks(payload)
    
    def _send_to_all_webhooks(self, payload: WebhookPayload) -> None:
        """Send payload to all enabled webhooks."""
        for webhook in self.webhooks:
            if webhook.enabled:
                self._send_with_retry(webhook, payload)
    
    def _send_with_retry(
        self,
        webhook: WebhookConfig,
        payload: WebhookPayload
    ) -> bool:
        """Send to a single webhook with retry logic."""
        payload_dict = asdict(payload)
        
        for attempt in range(webhook.retry_count):
            try:
                success = self._send_request(webhook, payload_dict)
                if success:
                    logger.info(f"Webhook sent successfully: {webhook.name}")
                    return True
                    
            except Exception as e:
                logger.warning(
                    f"Webhook attempt {attempt + 1}/{webhook.retry_count} "
                    f"failed for {webhook.name}: {e}"
                )
        
        logger.error(f"Webhook failed after {webhook.retry_count} attempts: {webhook.name}")
        return False
    
    def _send_request(
        self,
        webhook: WebhookConfig,
        payload: Dict[str, Any]
    ) -> bool:
        """Send HTTP POST request to webhook."""
        headers = {
            "Content-Type": "application/json",
            "User-Agent": "MisinformationDetector/1.0"
        }
        
        # Add signature if secret is configured
        if webhook.secret:
            payload_bytes = json.dumps(payload).encode('utf-8')
            signature = hmac.new(
                webhook.secret.encode('utf-8'),
                payload_bytes,
                hashlib.sha256
            ).hexdigest()
            headers["X-Webhook-Signature"] = f"sha256={signature}"
        
        try:
            response = requests.post(
                webhook.url,
                json=payload,
                headers=headers,
                timeout=webhook.timeout
            )
            
            return response.status_code in [200, 201, 202, 204]
            
        except requests.RequestException as e:
            logger.error(f"Request failed: {e}")
            return False
    
    def send_batch_notification(
        self,
        batch_id: str,
        total: int,
        completed: int,
        results_summary: Dict[str, int],
        async_send: bool = True
    ) -> None:
        """
        Send batch processing completion notification.
        
        Args:
            batch_id: Unique batch ID
            total: Total files in batch
            completed: Completed analyses
            results_summary: Summary of verdicts
            async_send: Whether to send asynchronously
        """
        payload = {
            "event_type": "batch.completed",
            "timestamp": datetime.now().isoformat(),
            "batch_id": batch_id,
            "total_files": total,
            "completed": completed,
            "results_summary": results_summary
        }
        
        if async_send:
            self._executor.submit(self._send_batch_to_all, payload)
        else:
            self._send_batch_to_all(payload)
    
    def _send_batch_to_all(self, payload: Dict) -> None:
        """Send batch payload to all webhooks."""
        for webhook in self.webhooks:
            if webhook.enabled:
                try:
                    self._send_request(webhook, payload)
                except Exception as e:
                    logger.error(f"Batch webhook failed: {e}")
    
    def test_webhook(self, url: str) -> Dict:
        """
        Test a webhook endpoint.
        
        Args:
            url: Webhook URL to test
            
        Returns:
            dict: Test result
        """
        test_payload = {
            "event_type": "test",
            "timestamp": datetime.now().isoformat(),
            "message": "Webhook test from Misinformation Detector"
        }
        
        try:
            response = requests.post(
                url,
                json=test_payload,
                headers={"Content-Type": "application/json"},
                timeout=10
            )
            
            return {
                "success": response.status_code in [200, 201, 202, 204],
                "status_code": response.status_code,
                "response": response.text[:200] if response.text else "",
                "message": "Webhook test successful" if response.ok else "Webhook test failed"
            }
            
        except requests.RequestException as e:
            return {
                "success": False,
                "status_code": None,
                "response": None,
                "message": f"Connection error: {str(e)}"
            }
    
    def shutdown(self):
        """Shutdown the executor."""
        self._executor.shutdown(wait=False)
        logger.info("WebhookManager shutdown")


# Singleton instance
_webhook_manager: Optional[WebhookManager] = None


def get_webhook_manager() -> WebhookManager:
    """Get singleton webhook manager instance."""
    global _webhook_manager
    if _webhook_manager is None:
        _webhook_manager = WebhookManager()
    return _webhook_manager
