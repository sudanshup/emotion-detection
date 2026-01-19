# 🎭 Emotion Detection

A BERT-based emotion detection system with a React web interface. Detects 7 emotions from text with 84% accuracy.

## ✨ Features

- 🧠 **BERT-based model** fine-tuned on GoEmotions dataset
- 📊 **7 emotions**: anger, fear, joy, love, sadness, surprise, neutral
- 🎯 **84% accuracy** with 0.756 F1 score
- 🔍 **Word importance visualization** showing which words influenced the prediction
- ⚡ **FastAPI backend** + **React frontend**
- 📱 **Responsive dark theme UI**

## 🚀 Quick Start

### 1. Train Model (Google Colab)

Open `Emotion_Detection.ipynb` in [Google Colab](https://colab.research.google.com), enable GPU, run all cells, and download:

- `emotion_model.pt`
- `model_config.json`

### 2. Run Backend

```bash
cd backend
pip install -r requirements.txt
# Place model files in parent directory
uvicorn main:app --reload --port 8000
```

### 3. Run Frontend

```bash
cd frontend
npm install
npm run dev
```

### 4. Open App

Visit **http://localhost:5173**

## 📁 Project Structure

```
├── Emotion_Detection_v2_Improved.ipynb  # Training notebook
├── backend/
│   ├── main.py              # FastAPI server
│   └── requirements.txt
├── frontend/
│   ├── src/
│   │   ├── App.jsx          # React component
│   │   └── App.css          # Styling
│   └── package.json
├── emotion_model.pt         # Trained model (after training)
└── model_config.json        # Model config (after training)
```

## 📊 Model Performance

| Metric         | Score             |
| -------------- | ----------------- |
| **Accuracy**   | 84%               |
| **Macro F1**   | 0.756             |
| **Best class** | Neutral (0.90 F1) |

| Emotion  | F1 Score |
| -------- | -------- |
| Neutral  | 0.90     |
| Love     | 0.89     |
| Fear     | 0.75     |
| Joy      | 0.73     |
| Anger    | 0.70     |
| Surprise | 0.70     |
| Sadness  | 0.63     |

## 🔧 Tech Stack

- **Model**: BERT (bert-base-uncased)
- **Training**: PyTorch, Transformers, Google Colab
- **Backend**: FastAPI, Uvicorn
- **Frontend**: React, Vite

## 📝 License

MIT
