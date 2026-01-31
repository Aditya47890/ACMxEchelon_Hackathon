# 🔍 Multi-Modal Misinformation Detection System

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-FF4B4B.svg)](https://streamlit.io/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-009688.svg)](https://fastapi.tiangolo.com/)

A state-of-the-art, production-ready multi-modal misinformation detection system that analyzes text, images, and videos to identify fake content, provide detailed explanations, and offer actionable insights.

## ✨ Features

### Core Detection Capabilities
- **🤖 AI-Generated Image Detection** - SDXL detector for synthetic image identification
- **🎭 Deepfake Video Detection** - CNN classifier with temporal consistency analysis
- **📝 AI Text Detection** - RoBERTa-based detector for AI-written content
- **🔗 Cross-Modal Consistency** - CLIP-based text-image semantic alignment
- **📅 Out-of-Context Detection** - Reverse image lookup for temporal misuse

### Advanced Features
- **📊 Detailed Explanations** - 300+ word multi-paragraph analysis via Gemini 1.5
- **🛡️ Adversarial Defense** - Preprocessing against perturbation attacks
- **📈 Interactive Visualizations** - Confidence gauges, modality charts, video timelines
- **💡 Counterfactual Suggestions** - What would make content more trustworthy
- **🌐 REST API** - FastAPI endpoints for programmatic access

## 🚀 Quick Start

### Prerequisites
- Python 3.9+
- CUDA-capable GPU (recommended for faster inference)

### Installation

```bash
# Clone the repository
cd Hack

# Create virtual environment
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux/Mac

# Install dependencies
pip install -r requirements.txt

# Configure environment
copy .env.example .env
# Edit .env with your API keys
```

### Configuration

Edit `.env` with your credentials:
```env
GEMINI_API_KEY=your_gemini_api_key_here
HF_TOKEN=your_huggingface_token  # Optional
```

### Running the Application

**Streamlit UI:**
```bash
streamlit run app.py
```

**REST API:**
```bash
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
```

**Evaluation:**
```bash
python -m evaluation.evaluate
```

## 📁 Project Structure

```
Hack/
├── app.py                    # Streamlit UI
├── requirements.txt          # Dependencies
├── .env                      # Environment variables
├── config/
│   ├── settings.py           # Configuration management
│   └── model_config.yaml     # Model hyperparameters
├── models/
│   ├── image_captioning.py   # BLIP image captioner
│   ├── cross_modal.py        # CLIP consistency checker
│   ├── ai_detector.py        # SDXL detector
│   ├── deepfake_detector.py  # Deepfake CNN classifier
│   ├── text_detector.py      # RoBERTa text detector
│   └── explanation_generator.py  # Gemini explainer
├── pipelines/
│   ├── text_pipeline.py      # Text preprocessing
│   ├── image_pipeline.py     # Image preprocessing
│   └── video_pipeline.py     # Video frame extraction
├── core/
│   ├── reasoning.py          # Main reasoning engine
│   ├── evidence_extractor.py # Evidence collection
│   ├── consistency_checker.py # Multi-level consistency
│   └── context_analyzer.py   # Out-of-context detection
├── utils/
│   ├── preprocessing.py      # Image/video utilities
│   ├── adversarial_defense.py # Defense mechanisms
│   ├── visualization.py      # Chart generation
│   └── metrics.py            # Evaluation metrics
├── evaluation/
│   ├── evaluate.py           # Main evaluation script
│   ├── metrics_calculator.py # Metric calculation
│   └── report_generator.py   # Report generation
├── api/
│   ├── main.py               # FastAPI endpoints
│   └── schemas.py            # Pydantic models
└── data/
    ├── indexed_images.json   # Out-of-context database
    └── evaluation_dataset.json # Test samples
```

## 🔬 Models Used

| Model | Purpose | Source |
|-------|---------|--------|
| BLIP | Image Captioning | Salesforce/blip-image-captioning-base |
| CLIP | Cross-Modal Similarity | openai/clip-vit-base-patch32 |
| SDXL Detector | AI Image Detection | Organika/sdxl-detector |
| RoBERTa | AI Text Detection | Hello-SimpleAI/chatgpt-detector-roberta |
| Gemini 1.5 Flash | Explanation Generation | Google AI |

## 🎯 Verdict Types

| Verdict | Confidence | Meaning |
|---------|------------|---------|
| ✅ **REAL** | High | Authentic content with matching caption |
| ❌ **FAKE** | High | AI-generated, manipulated, or deepfake |
| ⚠️ **MISLEADING** | Medium | Real content with mismatched/out-of-context caption |

## 📊 API Usage

### Analyze Image
```bash
curl -X POST "http://localhost:8000/analyze/image" \
  -F "image=@path/to/image.jpg" \
  -F "caption=Breaking news event today"
```

### Analyze Video
```bash
curl -X POST "http://localhost:8000/analyze/video" \
  -F "video=@path/to/video.mp4" \
  -F "caption=Recent protest footage"
```

See [API Documentation](./docs/API_DOCS.md) for complete reference.

## 🛡️ Adversarial Robustness

The system includes defense mechanisms against:
- **Gaussian Noise** - Random pixel perturbations
- **JPEG Compression** - Compression artifacts
- **Blur Attacks** - Intentional blurring

Enable via UI toggle or API parameter `enable_defense=true`.

## 📈 Evaluation

Run the evaluation suite:
```bash
python -m evaluation.evaluate
```

Expected metrics:
- Overall Accuracy: ~85%+
- Per-class F1 scores
- Robustness degradation analysis

## 🤝 Contributing

Contributions welcome! Please read our contribution guidelines.

## 📄 License

MIT License - see LICENSE file for details.

## 🙏 Acknowledgments

- Hugging Face Transformers
- Salesforce BLIP
- OpenAI CLIP
- Google Gemini
- Streamlit
- FastAPI
