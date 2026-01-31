# API Documentation

## Base URL
```
http://localhost:8000
```

## Endpoints

### Health Check
```
GET /health
```

Response:
```json
{
  "status": "healthy",
  "version": "1.0.0",
  "models_loaded": true
}
```

---

### Analyze Image
```
POST /analyze/image
Content-Type: multipart/form-data
```

Parameters:
| Field | Type | Required | Description |
|-------|------|----------|-------------|
| image | file | Yes | Image file (JPG, PNG, WebP) |
| caption | string | Yes | Caption/claim text (max 500 chars) |
| enable_defense | boolean | No | Enable adversarial defense (default: false) |

Response:
```json
{
  "verdict": "FAKE",
  "confidence": 0.87,
  "explanation": "Detailed multi-paragraph analysis...",
  "modality_scores": {
    "image_trust": 0.23,
    "text_trust": 0.85,
    "cross_modal_trust": 0.15,
    "context_trust": 0.90
  },
  "counterfactual": "To make this content more trustworthy...",
  "generated_caption": "A digitally created landscape with...",
  "clip_score": 0.15,
  "ai_probability": 0.92,
  "processing_time": 3.45
}
```

---

### Analyze Video
```
POST /analyze/video
Content-Type: multipart/form-data
```

Parameters:
| Field | Type | Required | Description |
|-------|------|----------|-------------|
| video | file | Yes | Video file (MP4, AVI, MOV) |
| caption | string | Yes | Caption/claim text (max 500 chars) |
| enable_defense | boolean | No | Enable adversarial defense (default: false) |

Response:
```json
{
  "verdict": "MISLEADING",
  "confidence": 0.78,
  "explanation": "Video analysis reveals...",
  "modality_scores": {...},
  "frame_count": 15,
  "frame_analysis": [
    {
      "frame_index": 0,
      "timestamp": 0,
      "clip_score": 0.42,
      "ai_probability": 0.12,
      "deepfake_probability": 0.08,
      "suspicious": false
    }
  ],
  "processing_time": 12.34
}
```

---

## Error Responses

```json
{
  "detail": "Error message description"
}
```

Status Codes:
- `200` - Success
- `400` - Bad Request (invalid file, etc.)
- `500` - Internal Server Error

---

## Example Usage

### Python
```python
import requests

response = requests.post(
    "http://localhost:8000/analyze/image",
    files={"image": open("photo.jpg", "rb")},
    data={"caption": "Breaking news from today", "enable_defense": "false"}
)
result = response.json()
print(f"Verdict: {result['verdict']} ({result['confidence']:.0%})")
```

### cURL
```bash
curl -X POST "http://localhost:8000/analyze/image" \
  -F "image=@photo.jpg" \
  -F "caption=Breaking news from today"
```

### JavaScript
```javascript
const formData = new FormData();
formData.append('image', fileInput.files[0]);
formData.append('caption', 'Breaking news');

fetch('http://localhost:8000/analyze/image', {
  method: 'POST',
  body: formData
})
.then(res => res.json())
.then(data => console.log(data.verdict));
```
