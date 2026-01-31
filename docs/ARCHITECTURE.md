# Architecture Overview

## System Design

```
┌─────────────────────────────────────────────────────────────────┐
│                         USER INTERFACE                           │
│  ┌─────────────────────────┐  ┌──────────────────────────────┐  │
│  │    Streamlit App        │  │      FastAPI REST API        │  │
│  │   Modern Dark Theme     │  │    Image/Video Endpoints     │  │
│  └───────────┬─────────────┘  └───────────────┬──────────────┘  │
└──────────────┼────────────────────────────────┼─────────────────┘
               │                                │
               ▼                                ▼
┌─────────────────────────────────────────────────────────────────┐
│                       REASONING ENGINE                           │
│  ┌──────────────┐  ┌───────────────┐  ┌──────────────────────┐  │
│  │   Evidence   │  │  Consistency  │  │     Context          │  │
│  │  Extractor   │  │   Checker     │  │    Analyzer          │  │
│  └──────────────┘  └───────────────┘  └──────────────────────┘  │
└─────────────────────────────┬───────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                         MODEL LAYER                              │
│  ┌────────────┐ ┌────────────┐ ┌───────────┐ ┌────────────────┐ │
│  │    BLIP    │ │   CLIP     │ │  SDXL Det │ │   Deepfake     │ │
│  │  Captioner │ │ Similarity │ │ AI Images │ │   Detector     │ │
│  └────────────┘ └────────────┘ └───────────┘ └────────────────┘ │
│  ┌────────────────────────┐  ┌────────────────────────────────┐ │
│  │    RoBERTa Text Det    │  │   Gemini Explanation Gen      │ │
│  └────────────────────────┘  └────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────┘
```

## Data Flow

```
Input (Image/Video + Caption)
       │
       ▼
┌──────────────────┐
│ Preprocessing    │ → Image resizing, validation, EXIF extraction
│ Pipelines        │ → Video frame extraction, text normalization
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│ Feature          │ → Generate image caption (BLIP)
│ Extraction       │ → Calculate CLIP similarity
│                  │ → Extract text entities
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│ Detection        │ → AI image detection (SDXL)
│ Models           │ → Deepfake detection (CNN)
│                  │ → AI text detection (RoBERTa)
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│ Consistency &    │ → Cross-modal alignment check
│ Context Analysis │ → Out-of-context detection
│                  │ → Entity verification
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│ Verdict          │ → Aggregate evidence scores
│ Determination    │ → Apply decision logic
│                  │ → Calculate confidence
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│ Explanation      │ → Generate detailed explanation (Gemini)
│ Generation       │ → Create counterfactual suggestions
└────────┬─────────┘
         │
         ▼
Output (Verdict + Confidence + Evidence + Explanation)
```

## Key Components

### 1. Reasoning Engine (core/reasoning.py)
Central orchestrator that coordinates all analysis steps and determines final verdict.

### 2. Model Wrappers (models/)
Unified interface for each ML model with lazy loading and batch processing.

### 3. Pipelines (pipelines/)
Preprocessing and validation for text, images, and videos.

### 4. Evidence System (core/)
Collects, structures, and weighs evidence from all modalities.

### 5. Explanation Generator (models/explanation_generator.py)
Uses Gemini API for detailed, human-readable explanations with fallback templates.

## Verdict Logic

```python
Score Weights:
- AI Generated Image: +0.4 to FAKE
- Low CLIP Score (<0.15): +0.3 to MISLEADING, +0.2 to FAKE
- Out-of-Context Match: +0.4 to MISLEADING
- Deepfake Detected: +0.4 to FAKE
- High Consistency + No AI: +0.2 to REAL

Final Verdict = max(REAL, FAKE, MISLEADING scores)
```
