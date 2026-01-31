"""
Report generator for evaluation results.

Author: Misinformation Detection Team
Version: 1.0.0
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional


class ReportGenerator:
    """Generator for evaluation reports."""
    
    def __init__(self, output_dir: Optional[str] = None):
        self.output_dir = Path(output_dir) if output_dir else Path(__file__).parent / "reports"
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def generate_json_report(self, results: Dict, filename: str = None) -> str:
        """Generate JSON report."""
        filename = filename or f"report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        filepath = self.output_dir / filename
        
        report = {
            "generated_at": datetime.now().isoformat(),
            "system": "Multi-Modal Misinformation Detection System",
            "version": "1.0.0",
            "results": results
        }
        
        with open(filepath, 'w') as f:
            json.dump(report, f, indent=2, default=str)
        
        return str(filepath)
    
    def generate_summary(self, results: Dict) -> str:
        """Generate text summary."""
        lines = [
            "=" * 60,
            "EVALUATION REPORT",
            "=" * 60,
            f"Generated: {datetime.now().isoformat()}",
            "",
            "ACCURACY METRICS",
            "-" * 40
        ]
        
        acc = results.get("accuracy", {})
        lines.append(f"Overall Accuracy: {acc.get('overall_accuracy', 0):.1%}")
        lines.append(f"Samples: {acc.get('correct', 0)}/{acc.get('total', 0)}")
        
        lines.append("")
        lines.append("PER-CLASS PERFORMANCE")
        lines.append("-" * 40)
        
        for label, data in acc.get("per_class", {}).items():
            lines.append(f"  {label}: {data.get('accuracy', 0):.1%} ({data.get('correct', 0)}/{data.get('total', 0)})")
        
        perf = results.get("performance", {})
        if perf:
            lines.extend([
                "",
                "PERFORMANCE METRICS",
                "-" * 40,
                f"Mean Inference Time: {perf.get('mean_inference_time', 0):.2f}s",
                f"Max Inference Time: {perf.get('max_inference_time', 0):.2f}s"
            ])
        
        lines.append("")
        lines.append("=" * 60)
        
        return "\n".join(lines)
