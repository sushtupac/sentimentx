import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TextClassificationPipeline
from dotenv import load_dotenv
import sys

# Add src to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

# Try to import explain_text, but make it optional
try:
    from src.explain import explain_text
    EXPLAIN_AVAILABLE = True
except ImportError as e:
    print(f"Warning: Could not import explain_text: {e}")
    EXPLAIN_AVAILABLE = False
    def explain_text(model_dir, text):
        return {"error": "LIME explanations not available"}

load_dotenv()
MODEL_DIR = os.getenv("MODEL_DIR", "./model")

app = FastAPI(title="SentimentX API", version="0.1")

class TextIn(BaseModel):
    text: str

# Load model on startup
try:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
    pipeline = TextClassificationPipeline(model=model, tokenizer=tokenizer, return_all_scores=True)
    print(" Model loaded successfully!")
except Exception as e:
    print(f" Model loading failed: {e}")
    tokenizer = None
    model = None
    pipeline = None

@app.get("/")
def root():
    return {"service": "SentimentX", "status": "ok"}

@app.get("/health")
def health_check():
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return {"status": "healthy", "explain_available": EXPLAIN_AVAILABLE}

@app.post("/predict")
def predict(payload: TextIn):
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    text = payload.text.strip()
    if not text:
        raise HTTPException(status_code=422, detail="No text provided")
    
    try:
        out = pipeline(text, truncation=True, max_length=512)[0]
        result = {item["label"]: float(item["score"]) for item in out}
        predicted = max(out, key=lambda x: x["score"])["label"]
        return {"text": text, "predicted_label": predicted, "scores": result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

@app.post("/explain")
def explain(payload: TextIn):
    if not EXPLAIN_AVAILABLE:
        raise HTTPException(status_code=501, detail="LIME explanations not available")
    
    text = payload.text.strip()
    if not text:
        raise HTTPException(status_code=422, detail="No text provided")
    try:
        explanation = explain_text(MODEL_DIR, text)
        return {"text": text, "explanation": explanation}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
