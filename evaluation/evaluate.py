"""
Main evaluation script for system performance testing.

Author: Misinformation Detection Team
Version: 1.0.0
"""

import json
import time
from pathlib import Path
from typing import Dict, List, Optional
from PIL import Image
import numpy as np
import logging

logger = logging.getLogger(__name__)


class Evaluator:
    """Main evaluator for the misinformation detection system."""
    
    def __init__(self, data_dir: Optional[str] = None):
        self.data_dir = Path(data_dir) if data_dir else Path(__file__).parent.parent / "data"
        self.dataset = self._load_dataset()
        self.results = []
    
    def _load_dataset(self) -> Dict:
        """Load evaluation dataset."""
        dataset_path = self.data_dir / "evaluation_dataset.json"
        try:
            with open(dataset_path) as f:
                return json.load(f)
        except FileNotFoundError:
            logger.error(f"Dataset not found: {dataset_path}")
            return {"samples": []}
    
    def run_full_evaluation(self, reasoning_engine=None) -> Dict:
        """Run full evaluation on all samples."""
        from core.reasoning import ReasoningEngine
        
        engine = reasoning_engine or ReasoningEngine()
        
        results = {
            "accuracy": {},
            "robustness": {},
            "performance": {},
            "explanation_quality": {},
            "detailed_results": []
        }
        
        predictions = []
        ground_truths = []
        inference_times = []
        
        for sample in self.dataset.get("samples", []):
            start_time = time.time()
            
            test_image = self._create_test_image(sample)
            caption = sample.get("caption", "")
            
            try:
                result = engine.analyze_image(test_image, caption)
                prediction = result.verdict
            except Exception as e:
                logger.error(f"Error on sample {sample['id']}: {e}")
                prediction = "ERROR"
            
            elapsed = time.time() - start_time
            inference_times.append(elapsed)
            
            predictions.append(prediction)
            ground_truths.append(sample["ground_truth"])
            
            results["detailed_results"].append({
                "sample_id": sample["id"],
                "caption": caption,
                "ground_truth": sample["ground_truth"],
                "prediction": prediction,
                "correct": prediction == sample["ground_truth"],
                "inference_time": elapsed
            })
        
        results["accuracy"] = self._calculate_accuracy(predictions, ground_truths)
        results["performance"] = {
            "mean_inference_time": np.mean(inference_times),
            "max_inference_time": np.max(inference_times),
            "min_inference_time": np.min(inference_times),
            "total_samples": len(predictions)
        }
        
        return results
    
    def _create_test_image(self, sample: Dict) -> Image.Image:
        """Create test image for sample."""
        sample_type = sample.get("type", "real")
        
        if sample_type == "ai_generated":
            img = Image.new('RGB', (512, 512), color=(128, 64, 255))
        elif sample_type == "caption_mismatch":
            img = Image.new('RGB', (512, 512), color=(255, 165, 0))
        else:
            img = Image.new('RGB', (512, 512), color=(64, 200, 128))
        
        return img
    
    def _calculate_accuracy(self, predictions: List[str], truths: List[str]) -> Dict:
        """Calculate accuracy metrics."""
        correct = sum(p == t for p, t in zip(predictions, truths))
        total = len(predictions)
        
        per_class = {}
        for label in ["REAL", "FAKE", "MISLEADING"]:
            label_truths = [i for i, t in enumerate(truths) if t == label]
            if label_truths:
                label_correct = sum(predictions[i] == truths[i] for i in label_truths)
                per_class[label] = {
                    "accuracy": label_correct / len(label_truths),
                    "total": len(label_truths),
                    "correct": label_correct
                }
        
        return {
            "overall_accuracy": correct / total if total > 0 else 0,
            "correct": correct,
            "total": total,
            "per_class": per_class
        }
    
    def evaluate_robustness(self, engine, sample_count: int = 10) -> Dict:
        """Evaluate robustness against adversarial attacks."""
        from utils.adversarial_defense import AdversarialDefense
        
        defense = AdversarialDefense()
        samples = self.dataset.get("samples", [])[:sample_count]
        
        attack_types = ["noise", "jpeg", "blur"]
        results = {"clean": [], "attacks": {}}
        
        for attack in attack_types:
            results["attacks"][attack] = {"without_defense": [], "with_defense": []}
        
        for sample in samples:
            image = self._create_test_image(sample)
            caption = sample["caption"]
            
            clean_result = engine.analyze_image(image, caption)
            results["clean"].append(clean_result.verdict == sample["ground_truth"])
            
            for attack in attack_types:
                attacked = defense.simulate_attack(image, attack)
                attacked_result = engine.analyze_image(attacked, caption)
                results["attacks"][attack]["without_defense"].append(
                    attacked_result.verdict == sample["ground_truth"]
                )
                
                defended = defense.defend(attacked)
                defended_result = engine.analyze_image(defended, caption)
                results["attacks"][attack]["with_defense"].append(
                    defended_result.verdict == sample["ground_truth"]
                )
        
        summary = {
            "clean_accuracy": np.mean(results["clean"]),
            "attacks": {}
        }
        
        for attack in attack_types:
            summary["attacks"][attack] = {
                "without_defense": np.mean(results["attacks"][attack]["without_defense"]),
                "with_defense": np.mean(results["attacks"][attack]["with_defense"]),
                "improvement": (
                    np.mean(results["attacks"][attack]["with_defense"]) -
                    np.mean(results["attacks"][attack]["without_defense"])
                )
            }
        
        return summary


def run_evaluation():
    """Run full evaluation and print results."""
    print("=" * 60)
    print("Multi-Modal Misinformation Detection System Evaluation")
    print("=" * 60)
    
    evaluator = Evaluator()
    
    print("\nLoaded dataset with", len(evaluator.dataset.get("samples", [])), "samples")
    print("\nNote: Full evaluation requires initialized models.")
    print("Run with models loaded for complete results.\n")
    
    basic_results = {
        "dataset_loaded": True,
        "sample_count": len(evaluator.dataset.get("samples", [])),
        "categories": evaluator.dataset.get("metadata", {}).get("categories", {})
    }
    
    print(json.dumps(basic_results, indent=2))
    return basic_results


if __name__ == "__main__":
    run_evaluation()
