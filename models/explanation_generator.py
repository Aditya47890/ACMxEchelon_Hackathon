"""
Explanation Generator using Gemini 1.5 Flash with LLaMA fallback.

This module generates detailed, evidence-based explanations for
misinformation detection verdicts.

Author: Misinformation Detection Team
Version: 1.0.0
"""

import os
import logging
from typing import Dict, Optional, Any
import google.generativeai as genai
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)


# Detailed prompt template for explanation generation
EXPLANATION_PROMPT_TEMPLATE = """You are an expert fact-checker and misinformation analyst specializing in multi-modal content verification. Your task is to analyze the provided evidence and generate a COMPREHENSIVE, DETAILED explanation that would help users understand why content has been classified as REAL, FAKE, or MISLEADING.

## EVIDENCE PROVIDED:

### User-Submitted Caption:
"{user_caption}"

### AI-Generated Image Description (from BLIP model):
"{generated_caption}"

### Cross-Modal Consistency Analysis:
- CLIP Similarity Score: {clip_score:.3f} (Scale: 0-1, where <0.15 = strong mismatch, 0.15-0.25 = moderate mismatch, >0.25 = consistent)
- Consistency Level: {consistency_level}

### AI-Generated Image Detection:
- AI Generation Probability: {ai_score:.1%}
- Detection Threshold: 70%
- Is AI-Generated: {is_ai_generated}

### Deepfake Analysis (if video):
- Deepfake Probability: {deepfake_score:.1%}
- Detection Threshold: 60%
- Is Deepfake: {is_deepfake}
- Faces Analyzed: {faces_detected}

### Text AI Detection:
- AI-Written Probability: {text_ai_score:.1%}
- Is AI Text: {is_ai_text}

### Out-of-Context Detection:
- Match Found: {context_match}
- Original Source: {original_source}
- Original Date: {original_date}
- Claimed Context: {claimed_context}

### Final Verdict:
- Classification: {verdict}
- Overall Confidence: {overall_confidence:.1%}

---

## YOUR TASK:

Generate a DETAILED, MULTI-PARAGRAPH explanation (minimum 300 words, targeting 400-500 words) that covers ALL of the following sections:

### 1. EXECUTIVE SUMMARY (2-3 sentences)
Start with the verdict in bold, followed by the primary reason and confidence level.

### 2. VISUAL ANALYSIS (1 paragraph)
- Describe what the image/video actually shows based on the AI-generated description
- Identify key visual elements
- Note any anomalies or synthetic patterns detected
- Mention specific AI generation indicators if detected

### 3. CAPTION-IMAGE CONSISTENCY (1 paragraph)
- Analyze how well the user's caption matches the visual content
- Cite the specific CLIP similarity score and explain what it means
- Identify specific discrepancies between caption and image
- Explain semantic misalignments

### 4. TECHNICAL EVIDENCE (1-2 paragraphs)
- Present AI image detection results with specific percentages
- Discuss deepfake analysis findings (if applicable)
- Explain what these technical indicators mean in plain language
- Compare scores against detection thresholds

### 5. CONTEXTUAL ANALYSIS (1 paragraph)
- Address any out-of-context detection findings
- Discuss temporal inconsistencies (old media presented as new)
- Note geographical mismatches
- Assess source credibility

### 6. CONFIDENCE ASSESSMENT (1 paragraph)
- Explain the overall confidence score
- Break down which factors increased or decreased confidence
- Discuss any uncertainty in the analysis
- Note if multiple signals agree or conflict

### 7. RECOMMENDATIONS (1 paragraph)
- Provide specific steps users can take to verify this content
- Suggest reliable sources to cross-reference
- List red flags to watch for in similar content
- Educate on how this type of misinformation typically spreads

---

## IMPORTANT RULES:
1. Be SPECIFIC and cite actual numbers from the evidence
2. Use professional, educational tone
3. Do NOT fabricate facts not present in the evidence
4. Do NOT add external information I haven't provided
5. Make the explanation accessible to non-technical readers
6. Use clear paragraph breaks between sections
7. Bold important terms and verdicts
8. Include the word count at the end in brackets

Generate the comprehensive explanation now:"""


class ExplanationGenerator:
    """
    Generator for detailed misinformation explanations.
    
    Uses Google Gemini 1.5 Flash as the primary model with
    local LLaMA as a fallback option.
    
    Attributes:
        api_key (str): Gemini API key
        model_name (str): Gemini model to use
        
    Example:
        >>> generator = ExplanationGenerator()
        >>> explanation = generator.generate(evidence_dict)
        >>> print(explanation)
    """
    
    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: str = "gemini-1.5-flash",
        temperature: float = 0.7,
        max_tokens: int = 2048
    ):
        """
        Initialize ExplanationGenerator.
        
        Args:
            api_key: Gemini API key (uses env var if not provided)
            model_name: Gemini model name
            temperature: Generation temperature
            max_tokens: Maximum output tokens
        """
        self.api_key = api_key or os.getenv("GEMINI_API_KEY", "")
        self.model_name = model_name
        self.temperature = temperature
        self.max_tokens = max_tokens
        
        self._gemini_available = False
        
        if self.api_key:
            try:
                genai.configure(api_key=self.api_key)
                self.model = genai.GenerativeModel(model_name)
                self._gemini_available = True
                logger.info("Gemini API initialized successfully")
            except Exception as e:
                logger.warning(f"Failed to initialize Gemini: {e}")
                self._gemini_available = False
        else:
            logger.warning("No Gemini API key provided")
    
    def generate(
        self,
        evidence: Dict[str, Any],
        use_fallback: bool = True
    ) -> str:
        """
        Generate a detailed explanation from evidence.
        
        Args:
            evidence: Dictionary containing all detection evidence
            use_fallback: Whether to use fallback if Gemini fails
            
        Returns:
            str: Detailed multi-paragraph explanation
        """
        # Prepare evidence values with defaults
        prepared_evidence = self._prepare_evidence(evidence)
        
        # Format the prompt
        prompt = EXPLANATION_PROMPT_TEMPLATE.format(**prepared_evidence)
        
        # Try Gemini first
        if self._gemini_available:
            try:
                explanation = self._generate_with_gemini(prompt)
                if explanation and len(explanation.split()) >= 200:
                    return explanation
            except Exception as e:
                logger.error(f"Gemini generation failed: {e}")
        
        # Fallback to local generation
        if use_fallback:
            logger.info("Using fallback explanation generation")
            return self._generate_fallback_explanation(prepared_evidence)
        
        return self._generate_fallback_explanation(prepared_evidence)
    
    def _prepare_evidence(self, evidence: Dict[str, Any]) -> Dict[str, Any]:
        """Prepare evidence dictionary with defaults."""
        return {
            "user_caption": evidence.get("user_caption", "No caption provided"),
            "generated_caption": evidence.get("generated_caption", "Unable to generate description"),
            "clip_score": evidence.get("clip_score", 0.5),
            "consistency_level": evidence.get("consistency_level", "unknown"),
            "ai_score": evidence.get("ai_score", 0.0),
            "is_ai_generated": evidence.get("is_ai_generated", False),
            "deepfake_score": evidence.get("deepfake_score", 0.0),
            "is_deepfake": evidence.get("is_deepfake", False),
            "faces_detected": evidence.get("faces_detected", 0),
            "text_ai_score": evidence.get("text_ai_score", 0.0),
            "is_ai_text": evidence.get("is_ai_text", False),
            "context_match": evidence.get("context_match", False),
            "original_source": evidence.get("original_source", "N/A"),
            "original_date": evidence.get("original_date", "N/A"),
            "claimed_context": evidence.get("claimed_context", "N/A"),
            "verdict": evidence.get("verdict", "UNKNOWN"),
            "overall_confidence": evidence.get("overall_confidence", 0.5)
        }
    
    def _generate_with_gemini(self, prompt: str) -> str:
        """Generate explanation using Gemini API."""
        generation_config = genai.GenerationConfig(
            temperature=self.temperature,
            max_output_tokens=self.max_tokens,
            top_p=0.95,
            top_k=40
        )
        
        response = self.model.generate_content(
            prompt,
            generation_config=generation_config
        )
        
        if response.text:
            return response.text.strip()
        return ""
    
    def _generate_fallback_explanation(self, evidence: Dict[str, Any]) -> str:
        """Generate a comprehensive fallback explanation when API is unavailable."""
        verdict = evidence["verdict"]
        confidence = evidence["overall_confidence"]
        
        # Build detailed explanation
        sections = []
        
        # Executive Summary
        if verdict == "FAKE":
            summary = f"**VERDICT: FAKE** ({confidence:.0%} confidence). This content has been classified as fake based on multiple detection signals including AI-generation markers and cross-modal inconsistencies. The analysis reveals significant evidence suggesting this content was artificially created or manipulated to deceive viewers."
        elif verdict == "MISLEADING":
            summary = f"**VERDICT: MISLEADING** ({confidence:.0%} confidence). This content appears to use genuine media in a misleading context. The image itself may be authentic, but it is being presented with claims that do not accurately represent its original source or meaning."
        else:
            summary = f"**VERDICT: REAL** ({confidence:.0%} confidence). Based on our multi-modal analysis, this content appears to be authentic. The various detection systems did not find significant evidence of manipulation, AI generation, or misleading context."
        sections.append(summary)
        
        # Visual Analysis
        visual_section = f"""**VISUAL ANALYSIS**

The automated image description system identified the visual content as: "{evidence['generated_caption']}". This AI-generated description provides an objective baseline for understanding what the image actually depicts. """
        
        if evidence["is_ai_generated"]:
            visual_section += f"Notably, our AI generation detector flagged this image with a {evidence['ai_score']:.1%} probability of being artificially generated. This suggests the image may have been created using tools like DALL-E, Midjourney, or Stable Diffusion rather than captured by a camera. Common indicators of AI-generated content include unusual textures, lighting inconsistencies, and anatomical anomalies."
        else:
            visual_section += f"The AI generation analysis returned a probability of {evidence['ai_score']:.1%}, which is below our 70% threshold for flagging synthetic content. This indicates the image exhibits characteristics consistent with authentic photographs."
        sections.append(visual_section)
        
        # Caption-Image Consistency
        consistency_section = f"""**CAPTION-IMAGE CONSISTENCY**

Our cross-modal analysis compared the user-provided caption against the visual content using CLIP, a state-of-the-art vision-language model. The similarity score was {evidence['clip_score']:.3f} on a 0-1 scale. """
        
        clip_score = evidence["clip_score"]
        if clip_score < 0.15:
            consistency_section += f"This score indicates a **strong mismatch** between what the caption claims and what the image actually shows. When the CLIP similarity falls below 0.15, it typically means the caption is describing something fundamentally different from the visual content. This is a significant red flag for potential misinformation."
        elif clip_score < 0.25:
            consistency_section += f"This represents a **moderate mismatch**, suggesting some discrepancy between the claimed narrative and the actual visual content. While not a definitive indicator of misinformation, this warrants additional scrutiny."
        else:
            consistency_section += f"This indicates **acceptable consistency** between the caption and image. The semantic content of both the text and visual elements appear to align reasonably well."
        
        consistency_section += f"\n\nThe user's caption states: \"{evidence['user_caption']}\"\nThe AI describes the image as: \"{evidence['generated_caption']}\""
        sections.append(consistency_section)
        
        # Technical Evidence
        tech_section = """**TECHNICAL EVIDENCE**

Our detection pipeline employs multiple specialized models to analyze different aspects of potential manipulation:\n\n"""
        
        tech_section += f"- **AI Image Generation Detection**: {evidence['ai_score']:.1%} probability (threshold: 70%)\n"
        tech_section += f"- **Deepfake Detection**: {evidence['deepfake_score']:.1%} probability (threshold: 60%), {evidence['faces_detected']} face(s) analyzed\n"
        tech_section += f"- **AI Text Detection**: {evidence['text_ai_score']:.1%} probability of machine-generated caption\n\n"
        
        if evidence["is_ai_generated"] or evidence["is_deepfake"]:
            tech_section += "The elevated detection scores indicate synthetic content markers. Modern AI-generated content can be highly convincing, but typically exhibits subtle statistical patterns that trained classifiers can identify."
        else:
            tech_section += "All detection scores remain below their respective thresholds, suggesting no strong evidence of synthetic manipulation in either the visual or textual content."
        sections.append(tech_section)
        
        # Contextual Analysis
        context_section = """**CONTEXTUAL ANALYSIS**\n\n"""
        
        if evidence["context_match"]:
            context_section += f"⚠️ **Out-of-Context Alert**: Our reverse image search database identified a potential match. The image appears to originate from: {evidence['original_source']}, dated {evidence['original_date']}. The current caption claims: \"{evidence['claimed_context']}\". This temporal or contextual mismatch is a common misinformation tactic where authentic images are repurposed with false narratives."
        else:
            context_section += "No matches were found in our indexed database of commonly misused images. This does not guarantee authenticity, but the image has not been flagged as a known example of out-of-context reuse."
        sections.append(context_section)
        
        # Confidence Assessment
        conf_section = f"""**CONFIDENCE ASSESSMENT**

The overall confidence of {confidence:.0%} reflects the aggregated certainty across all detection modalities. """
        
        if confidence >= 0.8:
            conf_section += "This high confidence level indicates strong agreement among multiple detection signals. The various analysis components consistently point toward the same conclusion."
        elif confidence >= 0.6:
            conf_section += "This moderate confidence level suggests reasonable certainty, though some detection signals may be ambiguous or conflicting. Users should consider additional verification."
        else:
            conf_section += "This lower confidence level indicates significant uncertainty in the analysis. The detection signals are mixed or inconclusive, warranting careful interpretation."
        sections.append(conf_section)
        
        # Recommendations
        rec_section = """**RECOMMENDATIONS**

To verify this content independently, we recommend the following steps:

1. **Reverse Image Search**: Use Google Images, TinEye, or Yandex to find other occurrences of this image
2. **Source Verification**: Check if reputable news organizations have reported on the claimed event
3. **Date Verification**: Look for EXIF metadata or contextual clues that confirm when the image was taken
4. **Cross-Reference**: Compare claims against fact-checking sites like Snopes, PolitiFact, or AFP Fact Check

**Red Flags to Watch For**: Emotional language, urgent calls to share, lack of credible sources, and images that seem too dramatic or perfectly composed for the described situation.

Remember that AI detection tools are not infallible. Use this analysis as one input among many when evaluating content credibility."""
        sections.append(rec_section)
        
        # Combine all sections
        full_explanation = "\n\n".join(sections)
        word_count = len(full_explanation.split())
        full_explanation += f"\n\n[Word count: {word_count}]"
        
        return full_explanation
    
    def generate_counterfactual(self, evidence: Dict[str, Any]) -> str:
        """
        Generate counterfactual suggestions for what would make content trustworthy.
        
        Args:
            evidence: Detection evidence
            
        Returns:
            str: Counterfactual suggestions
        """
        suggestions = []
        
        if evidence.get("is_ai_generated", False):
            suggestions.append(
                "• **Disclosure of AI generation**: If the caption clearly stated this was "
                "AI-generated art or a synthetic image, it would be transparent rather than deceptive."
            )
        
        if evidence.get("clip_score", 1.0) < 0.25:
            suggestions.append(
                "• **Accurate caption**: If the caption accurately described what the image shows "
                "rather than making unverified claims, the content would be more trustworthy."
            )
        
        if evidence.get("context_match", False):
            suggestions.append(
                f"• **Correct attribution**: If the caption acknowledged the original source "
                f"({evidence.get('original_source', 'original source')}) and date "
                f"({evidence.get('original_date', 'original date')}), this would not be misleading."
            )
        
        if evidence.get("is_deepfake", False):
            suggestions.append(
                "• **Authentic footage**: If the video used unmanipulated footage without "
                "face-swapping or synthetic manipulation, it would be considered genuine."
            )
        
        if not suggestions:
            suggestions.append(
                "• This content appears trustworthy. Continue to verify claims with multiple "
                "reliable sources for best practices."
            )
        
        return "**What would make this content more trustworthy:**\n\n" + "\n\n".join(suggestions)
    
    def __repr__(self) -> str:
        status = "available" if self._gemini_available else "fallback mode"
        return f"ExplanationGenerator(model='{self.model_name}', status='{status}')"
