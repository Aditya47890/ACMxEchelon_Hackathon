"""
Database module for analysis history storage.

Provides SQLite-based storage for analysis results
with filtering, search, and export capabilities.

Author: Misinformation Detection Team
Version: 1.0.0
"""

import sqlite3
import json
import logging
from typing import Dict, List, Optional
from datetime import datetime, timedelta
from pathlib import Path
from dataclasses import dataclass, asdict
import hashlib

logger = logging.getLogger(__name__)


@dataclass
class AnalysisRecord:
    """Record of a single analysis."""
    id: str
    timestamp: str
    media_type: str
    caption: str
    verdict: str
    confidence: float
    explanation: str
    evidence: Dict
    modality_scores: Dict
    file_hash: Optional[str] = None
    filename: Optional[str] = None
    processing_time: Optional[float] = None
    language: Optional[str] = None
    batch_id: Optional[str] = None


class AnalysisDatabase:
    """
    SQLite database for storing analysis history.
    
    Provides:
    - Storage for analysis results
    - Filtering by date, verdict, media type
    - Search functionality
    - Export to JSON/CSV
    """
    
    def __init__(self, db_path: Optional[str] = None):
        """
        Initialize the database.
        
        Args:
            db_path: Path to SQLite database file
        """
        if db_path is None:
            db_path = Path(__file__).parent.parent / "data" / "analysis_history.db"
        
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        
        self._init_database()
        logger.info(f"Database initialized at {self.db_path}")
    
    def _init_database(self):
        """Initialize database schema."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            # Main analysis table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS analyses (
                    id TEXT PRIMARY KEY,
                    timestamp TEXT NOT NULL,
                    media_type TEXT NOT NULL,
                    caption TEXT,
                    verdict TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    explanation TEXT,
                    evidence TEXT,
                    modality_scores TEXT,
                    file_hash TEXT,
                    filename TEXT,
                    processing_time REAL,
                    language TEXT,
                    batch_id TEXT
                )
            """)
            
            # Batch analysis table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS batches (
                    id TEXT PRIMARY KEY,
                    timestamp TEXT NOT NULL,
                    total_files INTEGER,
                    completed INTEGER DEFAULT 0,
                    status TEXT DEFAULT 'pending',
                    summary TEXT
                )
            """)
            
            # Webhook configurations table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS webhooks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    url TEXT NOT NULL,
                    name TEXT,
                    enabled INTEGER DEFAULT 1,
                    created_at TEXT,
                    last_triggered TEXT,
                    success_count INTEGER DEFAULT 0,
                    failure_count INTEGER DEFAULT 0
                )
            """)
            
            # Create indexes for faster queries
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_timestamp 
                ON analyses(timestamp)
            """)
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_verdict 
                ON analyses(verdict)
            """)
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_media_type 
                ON analyses(media_type)
            """)
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_batch 
                ON analyses(batch_id)
            """)
            
            conn.commit()
    
    def _get_connection(self) -> sqlite3.Connection:
        """Get database connection."""
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn
    
    def save_analysis(self, record: AnalysisRecord) -> str:
        """
        Save an analysis record to the database.
        
        Args:
            record: AnalysisRecord to save
            
        Returns:
            str: The record ID
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            cursor.execute("""
                INSERT OR REPLACE INTO analyses 
                (id, timestamp, media_type, caption, verdict, confidence,
                 explanation, evidence, modality_scores, file_hash, 
                 filename, processing_time, language, batch_id)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                record.id,
                record.timestamp,
                record.media_type,
                record.caption,
                record.verdict,
                record.confidence,
                record.explanation,
                json.dumps(record.evidence),
                json.dumps(record.modality_scores),
                record.file_hash,
                record.filename,
                record.processing_time,
                record.language,
                record.batch_id
            ))
            
            conn.commit()
            logger.info(f"Saved analysis: {record.id}")
            
        return record.id
    
    def get_analysis(self, analysis_id: str) -> Optional[AnalysisRecord]:
        """Get a single analysis by ID."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM analyses WHERE id = ?", (analysis_id,))
            row = cursor.fetchone()
            
            if row:
                return self._row_to_record(row)
        return None
    
    def get_history(
        self,
        limit: int = 50,
        offset: int = 0,
        verdict_filter: Optional[str] = None,
        media_type_filter: Optional[str] = None,
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
        search_query: Optional[str] = None
    ) -> List[AnalysisRecord]:
        """
        Get analysis history with optional filters.
        
        Args:
            limit: Maximum records to return
            offset: Pagination offset
            verdict_filter: Filter by verdict (REAL, FAKE, MISLEADING)
            media_type_filter: Filter by media type (image, video)
            date_from: Filter from date (ISO format)
            date_to: Filter to date (ISO format)
            search_query: Search in caption and explanation
            
        Returns:
            List of AnalysisRecord objects
        """
        query = "SELECT * FROM analyses WHERE 1=1"
        params = []
        
        if verdict_filter:
            query += " AND verdict = ?"
            params.append(verdict_filter)
        
        if media_type_filter:
            query += " AND media_type = ?"
            params.append(media_type_filter)
        
        if date_from:
            query += " AND timestamp >= ?"
            params.append(date_from)
        
        if date_to:
            query += " AND timestamp <= ?"
            params.append(date_to)
        
        if search_query:
            query += " AND (caption LIKE ? OR explanation LIKE ?)"
            search_term = f"%{search_query}%"
            params.extend([search_term, search_term])
        
        query += " ORDER BY timestamp DESC LIMIT ? OFFSET ?"
        params.extend([limit, offset])
        
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(query, params)
            rows = cursor.fetchall()
            
            return [self._row_to_record(row) for row in rows]
    
    def get_statistics(
        self,
        days: int = 30
    ) -> Dict:
        """
        Get analysis statistics.
        
        Args:
            days: Number of days to include
            
        Returns:
            dict: Statistics summary
        """
        cutoff = (datetime.now() - timedelta(days=days)).isoformat()
        
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            # Total count
            cursor.execute(
                "SELECT COUNT(*) FROM analyses WHERE timestamp >= ?",
                (cutoff,)
            )
            total = cursor.fetchone()[0]
            
            # Count by verdict
            cursor.execute("""
                SELECT verdict, COUNT(*) as count 
                FROM analyses 
                WHERE timestamp >= ?
                GROUP BY verdict
            """, (cutoff,))
            by_verdict = {row["verdict"]: row["count"] for row in cursor.fetchall()}
            
            # Count by media type
            cursor.execute("""
                SELECT media_type, COUNT(*) as count 
                FROM analyses 
                WHERE timestamp >= ?
                GROUP BY media_type
            """, (cutoff,))
            by_media = {row["media_type"]: row["count"] for row in cursor.fetchall()}
            
            # Average confidence
            cursor.execute(
                "SELECT AVG(confidence) FROM analyses WHERE timestamp >= ?",
                (cutoff,)
            )
            avg_confidence = cursor.fetchone()[0] or 0
            
            # Average processing time
            cursor.execute(
                "SELECT AVG(processing_time) FROM analyses WHERE timestamp >= ? AND processing_time IS NOT NULL",
                (cutoff,)
            )
            avg_time = cursor.fetchone()[0] or 0
            
            return {
                "period_days": days,
                "total_analyses": total,
                "by_verdict": by_verdict,
                "by_media_type": by_media,
                "average_confidence": round(avg_confidence, 3),
                "average_processing_time": round(avg_time, 2),
                "fake_rate": round(by_verdict.get("FAKE", 0) / total * 100, 1) if total > 0 else 0
            }
    
    def delete_analysis(self, analysis_id: str) -> bool:
        """Delete an analysis record."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM analyses WHERE id = ?", (analysis_id,))
            conn.commit()
            deleted = cursor.rowcount > 0
            if deleted:
                logger.info(f"Deleted analysis: {analysis_id}")
            return deleted
    
    def clear_history(self, before_date: Optional[str] = None) -> int:
        """
        Clear analysis history.
        
        Args:
            before_date: Only delete records before this date (ISO format)
            
        Returns:
            int: Number of records deleted
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            if before_date:
                cursor.execute(
                    "DELETE FROM analyses WHERE timestamp < ?",
                    (before_date,)
                )
            else:
                cursor.execute("DELETE FROM analyses")
            
            conn.commit()
            deleted = cursor.rowcount
            logger.info(f"Cleared {deleted} records from history")
            return deleted
    
    def export_to_json(
        self,
        filepath: str,
        filters: Optional[Dict] = None
    ) -> int:
        """
        Export history to JSON file.
        
        Args:
            filepath: Output file path
            filters: Optional filter parameters
            
        Returns:
            int: Number of records exported
        """
        filters = filters or {}
        records = self.get_history(limit=10000, **filters)
        
        data = [asdict(record) for record in records]
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Exported {len(data)} records to {filepath}")
        return len(data)
    
    def export_to_csv(
        self,
        filepath: str,
        filters: Optional[Dict] = None
    ) -> int:
        """
        Export history to CSV file.
        
        Args:
            filepath: Output file path
            filters: Optional filter parameters
            
        Returns:
            int: Number of records exported
        """
        import csv
        
        filters = filters or {}
        records = self.get_history(limit=10000, **filters)
        
        if not records:
            return 0
        
        fieldnames = [
            'id', 'timestamp', 'media_type', 'caption', 'verdict',
            'confidence', 'filename', 'processing_time', 'language'
        ]
        
        with open(filepath, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            
            for record in records:
                row = {k: getattr(record, k, '') for k in fieldnames}
                writer.writerow(row)
        
        logger.info(f"Exported {len(records)} records to {filepath}")
        return len(records)
    
    def _row_to_record(self, row: sqlite3.Row) -> AnalysisRecord:
        """Convert database row to AnalysisRecord."""
        return AnalysisRecord(
            id=row["id"],
            timestamp=row["timestamp"],
            media_type=row["media_type"],
            caption=row["caption"],
            verdict=row["verdict"],
            confidence=row["confidence"],
            explanation=row["explanation"],
            evidence=json.loads(row["evidence"]) if row["evidence"] else {},
            modality_scores=json.loads(row["modality_scores"]) if row["modality_scores"] else {},
            file_hash=row["file_hash"],
            filename=row["filename"],
            processing_time=row["processing_time"],
            language=row["language"],
            batch_id=row["batch_id"]
        )
    
    @staticmethod
    def generate_id() -> str:
        """Generate unique analysis ID."""
        import uuid
        return str(uuid.uuid4())[:8]
    
    @staticmethod
    def hash_file(data: bytes) -> str:
        """Generate file hash."""
        return hashlib.md5(data).hexdigest()


# Convenience function for quick access
def get_database() -> AnalysisDatabase:
    """Get default database instance."""
    return AnalysisDatabase()
