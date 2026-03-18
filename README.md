# BrainBrick Model Studio

> Fine-tune an open-source LLM on your domain Q&A data — no ML knowledge required.

## Files

```
brain-bricks/
├── backend/
│   ├── main.py           ← FastAPI server (training, eval, inference)
│   └── requirements.txt  ← Python dependencies
└──  frontend/
    └── index.html        ← Complete single-file React UI
```

---

## Local GPU machine

### Requirements
- Python 3.10+
- NVIDIA GPU with 6–12 GB VRAM (depending on model)
- CUDA 11.8+

### Backend
```bash
cd backend
pip install -r requirements.txt
LOG_LEVEL=DEBUG uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

### Frontend
```bash
# Just open the file in your browser
open frontend/index.html
# Or serve it:
cd frontend && python -m http.server 3000
```

---

## CSV format

Your file must have exactly two columns:

```csv
question,answer
What is the margin requirement for leveraged ETFs?,150% of the long market value must be deposited.
When must a KYC update be triggered?,KYC must be refreshed whenever a material change in client circumstances is detected.
```

Column names are case-insensitive. Extra columns are ignored.

---

## Model recommendations

| Model | Size | Free Colab? | Best for |
|-------|------|-------------|----------|
| Phi-3 Mini | 3.8B | ✅ Yes | Best free-tier option |
| Mistral 7B Instruct | 7B | ✅ Pro / T4 | Highest accuracy |
| Gemma 2B | 2B | ✅ Yes | Fastest iteration |
| LLaMA 3.2 3B | 3B | ✅ Yes | Tiny footprint |
| Qwen 2.5 1.5B | 1.5B | ✅ Yes | Great for structured Q&A |

---

## Architecture

```
CSV upload → FastAPI → QLoRA fine-tune (HuggingFace PEFT)
                    ↓
              Live SSE stream → loss chart + GPU stats
                    ↓
              Auto-eval on held-out 10%
                    ↓
         Side-by-side chat: base vs fine-tuned
```

Training uses **QLoRA** (4-bit quantization + LoRA adapters) so the entire
fine-tuning run fits on a single consumer GPU.
