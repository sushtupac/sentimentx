FROM python:3.10-slim

WORKDIR /app

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

COPY app/ ./app/
COPY src/ ./src/
COPY .env .

RUN mkdir -p ./model

EXPOSE 8000

WORKDIR /app/app
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
