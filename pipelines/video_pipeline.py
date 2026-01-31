"""
Video Processing Pipeline.

Handles video validation, frame extraction, and preparation for analysis.

Author: Misinformation Detection Team
Version: 1.0.0
"""

import os
import tempfile
from PIL import Image
import numpy as np
from typing import Optional, Tuple, Dict, List, Union
from dataclasses import dataclass
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


@dataclass
class ExtractedFrame:
    """Container for extracted video frame."""
    image: Image.Image
    timestamp: float
    frame_number: int


@dataclass
class ProcessedVideo:
    """Container for processed video data."""
    frames: List[ExtractedFrame]
    duration: float
    fps: float
    resolution: Tuple[int, int]
    frame_count: int
    file_size_bytes: int
    is_valid: bool
    has_audio: bool
    error_message: Optional[str] = None


class VideoPipeline:
    """Pipeline for video preprocessing and frame extraction."""
    
    SUPPORTED_FORMATS = {'.mp4', '.avi', '.mov', '.mkv', '.webm'}
    
    def __init__(
        self,
        max_duration_seconds: int = 60,
        frame_interval: float = 2.0,
        max_frames: int = 15,
        target_frame_size: Tuple[int, int] = (512, 512)
    ):
        self.max_duration = max_duration_seconds
        self.frame_interval = frame_interval
        self.max_frames = max_frames
        self.target_size = target_frame_size
    
    def process(self, video_source: Union[str, Path, bytes]) -> ProcessedVideo:
        """Process video and extract frames."""
        try:
            import cv2
        except ImportError:
            return self._get_error_result("OpenCV not installed")
        
        try:
            video_path, file_size, is_temp = self._prepare_video(video_source)
            cap = cv2.VideoCapture(str(video_path))
            
            if not cap.isOpened():
                return self._get_error_result("Could not open video file")
            
            fps = cap.get(cv2.CAP_PROP_FPS)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            duration = total_frames / fps if fps > 0 else 0
            
            if duration > self.max_duration:
                cap.release()
                if is_temp:
                    os.unlink(video_path)
                return self._get_error_result(f"Video exceeds {self.max_duration}s limit")
            
            frames = self._extract_frames(cap, fps, duration)
            cap.release()
            
            if is_temp:
                os.unlink(video_path)
            
            has_audio = self._check_audio(video_path) if not is_temp else False
            
            return ProcessedVideo(
                frames=frames, duration=duration, fps=fps,
                resolution=(width, height), frame_count=len(frames),
                file_size_bytes=file_size, is_valid=True, has_audio=has_audio
            )
        except Exception as e:
            logger.error(f"Error processing video: {e}")
            return self._get_error_result(str(e))
    
    def _prepare_video(self, source) -> Tuple[str, int, bool]:
        """Prepare video file for processing."""
        if isinstance(source, (str, Path)):
            path = Path(source)
            return str(path), path.stat().st_size, False
        if isinstance(source, bytes):
            temp = tempfile.NamedTemporaryFile(suffix='.mp4', delete=False)
            temp.write(source)
            temp.close()
            return temp.name, len(source), True
        raise ValueError(f"Unsupported video source: {type(source)}")
    
    def _extract_frames(self, cap, fps: float, duration: float) -> List[ExtractedFrame]:
        """Extract frames at regular intervals."""
        import cv2
        frames = []
        frame_times = []
        
        current_time = 0
        while current_time < duration and len(frames) < self.max_frames:
            frame_times.append(current_time)
            current_time += self.frame_interval
        
        for i, timestamp in enumerate(frame_times):
            frame_number = int(timestamp * fps)
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
            ret, frame = cap.read()
            
            if ret:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                pil_image = Image.fromarray(frame_rgb)
                pil_image.thumbnail(self.target_size, Image.Resampling.LANCZOS)
                
                frames.append(ExtractedFrame(
                    image=pil_image,
                    timestamp=timestamp,
                    frame_number=frame_number
                ))
        
        return frames
    
    def _check_audio(self, video_path: str) -> bool:
        """Check if video has audio track."""
        try:
            import cv2
            cap = cv2.VideoCapture(video_path)
            has_audio = cap.get(cv2.CAP_PROP_AUDIO_DATA) is not None
            cap.release()
            return has_audio
        except:
            return False
    
    def _get_error_result(self, error: str) -> ProcessedVideo:
        """Return error result."""
        return ProcessedVideo(
            frames=[], duration=0, fps=0, resolution=(0, 0),
            frame_count=0, file_size_bytes=0, is_valid=False,
            has_audio=False, error_message=error
        )
    
    def get_frame_at_time(self, video_path: str, timestamp: float) -> Optional[Image.Image]:
        """Get a single frame at specific timestamp."""
        import cv2
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return None
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_number = int(timestamp * fps)
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        ret, frame = cap.read()
        cap.release()
        if ret:
            return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        return None
