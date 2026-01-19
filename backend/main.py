"""
Emotion Detection FastAPI Backend

A minimal API for emotion detection with enhanced preprocessing.
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
import torch
import torch.nn as nn
from transformers import BertTokenizer, BertModel
import emoji
import re
import json
import os

# ============================================================
# APP SETUP
# ============================================================

app = FastAPI(
    title="Emotion Detection API",
    description="Detect emotions in text with top-k predictions and attention visualization",
    version="1.0.0"
)

# CORS for React frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000", "*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============================================================
# PREPROCESSING (matches notebook implementation)
# ============================================================

SLANG_MAP = {
    'lol': 'laughing out loud', 'lmao': 'laughing hard', 'omg': 'oh my god',
    'wtf': 'what the heck', 'tbh': 'to be honest', 'idk': 'i do not know',
    'smh': 'shaking my head', 'brb': 'be right back', 'btw': 'by the way',
    'thx': 'thanks', 'pls': 'please', 'u': 'you', 'ur': 'your', 'r': 'are',
}

NEGATION_WORDS = {'not', "n't", 'no', 'never', 'neither', 'nobody', 'nothing', 'nowhere', 'hardly', 'barely'}


def expand_hashtags(text: str) -> str:
    """Expand hashtags: #SoHappy -> so happy"""
    def split_hashtag(match):
        tag = match.group(1)
        words = re.sub(r'([a-z])([A-Z])', r'\1 \2', tag)
        return words.lower()
    return re.sub(r'#(\w+)', split_hashtag, text)


def preprocess_text(text: str) -> str:
    """
    Simplified preprocessing - removes features that don't work with untrained model.
    
    Working features kept:
    - Emoji to text conversion
    - Hashtag expansion
    - Slang expansion
    - URL/mention removal
    - Lowercase normalization
    """
    if not text or not isinstance(text, str):
        return ""
    
    # Expand hashtags
    text = expand_hashtags(text)
    
    # Convert emojis to text
    text = emoji.demojize(text, delimiters=(" ", " "))
    text = text.replace("_", " ").replace(":", "")
    
    # Lowercase
    text = text.lower()
    
    # Remove URLs and mentions
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'@\w+', '', text)
    
    # Expand slang
    words = text.split()
    words = [SLANG_MAP.get(w, w) for w in words]
    text = ' '.join(words)
    
    # Reduce repeated chars (sooooo -> soo)
    text = re.sub(r'(.)\1{2,}', r'\1\1', text)
    
    # Clean whitespace
    text = ' '.join(text.split())
    
    return text.strip()


# ============================================================
# MODEL
# ============================================================

class EmotionClassifier(nn.Module):
    """BERT-based emotion classifier - matches notebook architecture."""
    
    def __init__(self, model_name: str, num_labels: int, dropout: float = 0.1):
        super().__init__()
        # Use base_model to match saved weights from notebook
        self.base_model = BertModel.from_pretrained(model_name, output_attentions=True)
        self.hidden_size = self.base_model.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.hidden_size, num_labels)
    
    def forward(self, input_ids, attention_mask, return_attention=False):
        outputs = self.base_model(input_ids=input_ids, attention_mask=attention_mask)
        
        if hasattr(outputs, 'pooler_output') and outputs.pooler_output is not None:
            cls_output = outputs.pooler_output
        else:
            cls_output = outputs.last_hidden_state[:, 0, :]
        
        cls_output = self.dropout(cls_output)
        logits = self.classifier(cls_output)
        
        if return_attention:
            attention = outputs.attentions[-1].mean(dim=1)
            return logits, attention
        return logits


# ============================================================
# GLOBAL MODEL STATE
# ============================================================

# Default configuration (used if no trained model is found)
DEFAULT_CONFIG = {
    'model_name': 'bert-base-uncased',
    'max_length': 128,
    'emotion_labels': ['anger', 'fear', 'joy', 'love', 'sadness', 'surprise', 'neutral'],
}

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = None
tokenizer = None
config = None


def load_model():
    """Load the trained model or initialize a new one."""
    global model, tokenizer, config
    
    # Try to load saved config
    config_path = os.path.join(os.path.dirname(__file__), '..', 'model_config.json')
    model_path = os.path.join(os.path.dirname(__file__), '..', 'emotion_model.pt')
    
    if os.path.exists(config_path):
        with open(config_path, 'r') as f:
            config = json.load(f)
    else:
        config = DEFAULT_CONFIG
    
    # Load tokenizer
    tokenizer = BertTokenizer.from_pretrained(config['model_name'])
    
    # Load model
    num_labels = len(config['emotion_labels'])
    model = EmotionClassifier(config['model_name'], num_labels)
    
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
        print(f"Loaded trained model from {model_path}")
    else:
        print("Warning: No trained model found. Using untrained model.")
    
    model.to(device)
    model.eval()


# ============================================================
# API SCHEMAS
# ============================================================

class PredictRequest(BaseModel):
    text: str
    top_k: int = 3
    include_attention: bool = False


class EmotionScore(BaseModel):
    emotion: str
    confidence: float


class AttentionData(BaseModel):
    tokens: List[str]
    weights: List[float]


class PredictResponse(BaseModel):
    text: str
    processed_text: str
    primary_emotion: str
    primary_confidence: float
    top_emotions: List[EmotionScore]
    attention: Optional[AttentionData] = None


class BatchPredictRequest(BaseModel):
    texts: List[str]
    top_k: int = 3


class BatchPredictResponse(BaseModel):
    results: List[PredictResponse]


# ============================================================
# API ENDPOINTS
# ============================================================

@app.on_event("startup")
async def startup():
    """Load model on startup."""
    load_model()


@app.get("/")
async def root():
    """Health check endpoint."""
    return {
        "status": "ok",
        "model": config['model_name'] if config else "not loaded",
        "emotions": config['emotion_labels'] if config else [],
    }


@app.post("/predict", response_model=PredictResponse)
async def predict(request: PredictRequest):
    """Predict emotion for a single text."""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    # Preprocess
    processed = preprocess_text(request.text)
    
    # Tokenize
    encoding = tokenizer(
        processed,
        add_special_tokens=True,
        max_length=config['max_length'],
        padding='max_length',
        truncation=True,
        return_tensors='pt'
    )
    
    input_ids = encoding['input_ids'].to(device)
    attention_mask = encoding['attention_mask'].to(device)
    
    # Predict
    with torch.no_grad():
        if request.include_attention:
            logits, attention = model(input_ids, attention_mask, return_attention=True)
        else:
            logits = model(input_ids, attention_mask)
            attention = None
        
        probs = torch.softmax(logits, dim=1)[0]
    
    # Get top-k
    top_probs, top_indices = torch.topk(probs, k=min(request.top_k, len(config['emotion_labels'])))
    
    idx_to_label = {i: l for i, l in enumerate(config['emotion_labels'])}
    top_emotions = [
        EmotionScore(emotion=idx_to_label[idx.item()], confidence=round(prob.item(), 4))
        for idx, prob in zip(top_indices, top_probs)
    ]
    
    response = PredictResponse(
        text=request.text,
        processed_text=processed,
        primary_emotion=top_emotions[0].emotion,
        primary_confidence=top_emotions[0].confidence,
        top_emotions=top_emotions,
    )
    
    # Add attention if requested
    if request.include_attention and attention is not None:
        cls_attention = attention[0, 0, :].cpu().numpy()
        tokens = tokenizer.convert_ids_to_tokens(input_ids[0])
        actual_length = attention_mask[0].sum().item()
        
        response.attention = AttentionData(
            tokens=tokens[:int(actual_length)],
            weights=[round(w, 4) for w in cls_attention[:int(actual_length)].tolist()]
        )
    
    return response


@app.post("/predict/batch", response_model=BatchPredictResponse)
async def predict_batch(request: BatchPredictRequest):
    """Predict emotions for multiple texts."""
    results = []
    for text in request.texts:
        result = await predict(PredictRequest(text=text, top_k=request.top_k))
        results.append(result)
    return BatchPredictResponse(results=results)


@app.get("/emotions")
async def get_emotions():
    """Get list of supported emotions."""
    return {"emotions": config['emotion_labels'] if config else []}
