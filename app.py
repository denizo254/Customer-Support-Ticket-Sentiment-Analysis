from fastapi import FastAPI
from pydantic import BaseModel
import pickle

# Load model + vectorizer
with open("airline_sentiment_logreg_smote.pkl", "rb") as f:
    saved = pickle.load(f)

model = saved["model"]
vectorizer = saved["vectorizer"]

# Init FastAPI app
app = FastAPI(title="Airline Sentiment API")

# Request schema
class TextInput(BaseModel):
    text: str

@app.get("/")
def home():
    return {"message": "Airline Sentiment API is running 🚀"}

@app.post("/predict")
def predict_sentiment(input: TextInput):
    # Transform input text
    X = vectorizer.transform([input.text])
    # Predict
    pred = model.predict(X)[0]
    # Get probability scores
    probs = model.predict_proba(X)[0]
    return {
        "text": input.text,
        "prediction": pred,
        "confidence": {
            "negative": float(probs[0]),
            "neutral": float(probs[1]),
            "positive": float(probs[2]),
        },
    }

# Run locally: uvicorn app:app --reload