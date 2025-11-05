# SentimentX - Sentiment Analysis API

A lightweight FastAPI service for sentiment analysis with LIME explanations.

## 🚀 Quick Start

\`\`\`bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train model (small dataset for quick testing)
python train_model.py

# 3. Run API
python run.py
\`\`\`

## 📡 API Usage

\`\`\`bash
# Predict sentiment
curl -X POST "http://localhost:8000/predict" \\
     -H "Content-Type: application/json" \\
     -d '{\""text\"": \""I love this movie!\""}'

# Get explanation
curl -X POST "http://localhost:8000/explain" \\
     -H "Content-Type: application/json" \\
     -d '{\""text\"": \""I love this movie!\""}'
\`\`\`

## 🐳 Docker

\`\`\`bash
docker build -t sentimentx .
docker run -p 8000:8000 sentimentx
\`\`\`

## 🧪 Tests

\`\`\`bash
pytest tests/
\`\`\`
