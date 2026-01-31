"""
Source Verifier for fact-checking API integration.

This module integrates with external fact-checking services
to verify claims and detect known misinformation.

Author: Misinformation Detection Team
Version: 1.0.0
"""

import os
import logging
import hashlib
import requests
from typing import Dict, List, Optional
from dataclasses import dataclass
from datetime import datetime
import json

logger = logging.getLogger(__name__)


@dataclass
class FactCheckResult:
    """Result from a fact-check query."""
    claim: str
    rating: str
    source: str
    url: str
    publisher: str
    date_published: Optional[str] = None
    explanation: Optional[str] = None


class SourceVerifier:
    """
    Verifier for checking claims against fact-checking services.
    
    Integrates with:
    - Google Fact Check Tools API
    - ClaimBuster API
    """
    
    def __init__(
        self,
        google_api_key: Optional[str] = None,
        claimbuster_api_key: Optional[str] = None
    ):
        """
        Initialize the source verifier.
        
        Args:
            google_api_key: Google Fact Check API key
            claimbuster_api_key: ClaimBuster API key
        """
        self.google_api_key = google_api_key or os.getenv("GOOGLE_FACTCHECK_API_KEY")
        self.claimbuster_api_key = claimbuster_api_key or os.getenv("CLAIMBUSTER_API_KEY")
        
        self.google_endpoint = "https://factchecktools.googleapis.com/v1alpha1/claims:search"
        self.claimbuster_endpoint = "https://idir.uta.edu/claimbuster/api/v2/score/text/"
        
        # Cache for recent queries
        self._cache = {}
        
        logger.info("SourceVerifier initialized")
    
    def verify(
        self,
        text: str,
        language_code: str = "en"
    ) -> Dict:
        """
        Verify a claim or text against fact-checking sources.
        
        Args:
            text: Text to verify
            language_code: ISO language code
            
        Returns:
            dict: Verification results
        """
        # Check cache first
        cache_key = self._get_cache_key(text)
        if cache_key in self._cache:
            logger.info("Returning cached result")
            return self._cache[cache_key]
        
        results = {
            "query": text,
            "timestamp": datetime.now().isoformat(),
            "google_results": [],
            "claimbuster_score": None,
            "combined_rating": None,
            "fact_checks_found": 0,
            "is_claim_worthy": False,
            "verification_status": "unverified",
            "sources": []
        }
        
        # Query Google Fact Check API
        if self.google_api_key:
            google_results = self._query_google_factcheck(text, language_code)
            results["google_results"] = google_results
            results["fact_checks_found"] += len(google_results)
        
        # Query ClaimBuster API
        if self.claimbuster_api_key:
            cb_result = self._query_claimbuster(text)
            results["claimbuster_score"] = cb_result
            if cb_result and cb_result.get("score", 0) > 0.5:
                results["is_claim_worthy"] = True
        
        # Determine combined rating
        results["combined_rating"] = self._determine_combined_rating(results)
        results["verification_status"] = self._determine_status(results)
        
        # Extract unique sources
        sources = set()
        for result in results["google_results"]:
            if result.get("publisher"):
                sources.add(result["publisher"])
        results["sources"] = list(sources)
        
        # Generate summary
        results["summary"] = self._generate_summary(results)
        
        # Cache result
        self._cache[cache_key] = results
        
        return results
    
    def _query_google_factcheck(
        self,
        text: str,
        language_code: str = "en"
    ) -> List[Dict]:
        """Query Google Fact Check Tools API."""
        results = []
        
        try:
            params = {
                "key": self.google_api_key,
                "query": text,
                "languageCode": language_code
            }
            
            response = requests.get(
                self.google_endpoint,
                params=params,
                timeout=10
            )
            
            if response.status_code == 200:
                data = response.json()
                claims = data.get("claims", [])
                
                for claim in claims[:5]:  # Limit to 5 results
                    claim_review = claim.get("claimReview", [{}])[0]
                    
                    results.append({
                        "claim_text": claim.get("text", ""),
                        "claimant": claim.get("claimant", "Unknown"),
                        "claim_date": claim.get("claimDate"),
                        "rating": claim_review.get("textualRating", "N/A"),
                        "title": claim_review.get("title", ""),
                        "url": claim_review.get("url", ""),
                        "publisher": claim_review.get("publisher", {}).get("name", "Unknown"),
                        "review_date": claim_review.get("reviewDate")
                    })
                    
                logger.info(f"Google Fact Check returned {len(results)} results")
            else:
                logger.warning(f"Google Fact Check API error: {response.status_code}")
                
        except Exception as e:
            logger.error(f"Google Fact Check query failed: {e}")
        
        return results
    
    def _query_claimbuster(self, text: str) -> Optional[Dict]:
        """Query ClaimBuster API for claim-worthiness score."""
        try:
            headers = {
                "x-api-key": self.claimbuster_api_key,
                "Content-Type": "application/json"
            }
            
            response = requests.post(
                self.claimbuster_endpoint,
                headers=headers,
                json={"input_text": text},
                timeout=10
            )
            
            if response.status_code == 200:
                data = response.json()
                
                # ClaimBuster returns scores per sentence
                results = data.get("results", [])
                if results:
                    # Get average score
                    scores = [r.get("score", 0) for r in results]
                    avg_score = sum(scores) / len(scores) if scores else 0
                    
                    return {
                        "score": avg_score,
                        "sentences": len(results),
                        "is_check_worthy": avg_score > 0.5,
                        "details": results[:3]  # Top 3 sentences
                    }
            else:
                logger.warning(f"ClaimBuster API error: {response.status_code}")
                
        except Exception as e:
            logger.error(f"ClaimBuster query failed: {e}")
        
        return None
    
    def _determine_combined_rating(self, results: Dict) -> str:
        """Determine combined rating from all sources."""
        ratings = []
        
        # Process Google results
        for result in results["google_results"]:
            rating = result.get("rating", "").lower()
            if "false" in rating or "fake" in rating or "pants on fire" in rating:
                ratings.append("false")
            elif "true" in rating or "correct" in rating or "accurate" in rating:
                ratings.append("true")
            elif "misleading" in rating or "mostly false" in rating:
                ratings.append("misleading")
            elif "half" in rating or "mixture" in rating or "partly" in rating:
                ratings.append("mixed")
        
        if not ratings:
            return "unverified"
        
        # Determine majority
        from collections import Counter
        counts = Counter(ratings)
        most_common = counts.most_common(1)[0][0]
        
        return most_common
    
    def _determine_status(self, results: Dict) -> str:
        """Determine overall verification status."""
        if results["fact_checks_found"] > 0:
            rating = results["combined_rating"]
            if rating in ["false", "fake"]:
                return "debunked"
            elif rating in ["true", "accurate"]:
                return "verified"
            elif rating in ["misleading", "mixed"]:
                return "disputed"
            return "partially_verified"
        
        if results.get("is_claim_worthy"):
            return "unverified_claim"
        
        return "not_a_claim"
    
    def _generate_summary(self, results: Dict) -> str:
        """Generate human-readable summary."""
        status = results["verification_status"]
        
        if status == "debunked":
            sources = ", ".join(results["sources"][:3])
            return f"This claim has been DEBUNKED by fact-checkers ({sources}). Multiple independent sources have rated this as false or misleading."
        
        elif status == "verified":
            sources = ", ".join(results["sources"][:3])
            return f"This claim has been VERIFIED as true by fact-checkers ({sources})."
        
        elif status == "disputed":
            return "This claim is DISPUTED. Fact-checkers have mixed opinions or found it partially true/false."
        
        elif status == "partially_verified":
            return f"Found {results['fact_checks_found']} related fact-checks. Review sources for detailed verification."
        
        elif status == "unverified_claim":
            score = results.get("claimbuster_score", {}).get("score", 0)
            return f"This appears to be a check-worthy claim (score: {score:.2f}) but no fact-checks were found."
        
        return "No fact-checks found for this content."
    
    def _get_cache_key(self, text: str) -> str:
        """Generate cache key for a query."""
        return hashlib.md5(text.lower().strip().encode()).hexdigest()
    
    def get_known_misinformation_patterns(self) -> List[Dict]:
        """Get list of known misinformation patterns."""
        return [
            {"pattern": "5G causes", "category": "health", "status": "false"},
            {"pattern": "vaccines cause autism", "category": "health", "status": "false"},
            {"pattern": "election was stolen", "category": "politics", "status": "disputed"},
            {"pattern": "climate change is a hoax", "category": "science", "status": "false"},
            {"pattern": "flat earth", "category": "science", "status": "false"},
        ]
    
    def quick_check(self, text: str) -> Dict:
        """Quick pattern-based check without API calls."""
        text_lower = text.lower()
        
        patterns = self.get_known_misinformation_patterns()
        matches = []
        
        for pattern in patterns:
            if pattern["pattern"].lower() in text_lower:
                matches.append(pattern)
        
        if matches:
            return {
                "has_known_patterns": True,
                "patterns_matched": matches,
                "risk_level": "high" if len(matches) > 1 else "medium",
                "recommendation": "This text contains known misinformation patterns. Professional fact-checking recommended."
            }
        
        return {
            "has_known_patterns": False,
            "patterns_matched": [],
            "risk_level": "low",
            "recommendation": "No known misinformation patterns detected in quick check."
        }
    
    def clear_cache(self):
        """Clear the query cache."""
        self._cache.clear()
        logger.info("Cache cleared")
