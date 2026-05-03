from fastapi import FastAPI
from app.schemas import PredictRequest, PredictResponse
from app.predictor import predictor

app = FastAPI(
    title="Sentiment Analysis API",
    description="Send a review, get back positive or negative with confidence score.",
    version="1.0.0"
)

@app.get("/health")
def health():
    return {"status": "ok", "message": "API is running"}

@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    result = predictor.predict(req.text)
    return PredictResponse(**result)