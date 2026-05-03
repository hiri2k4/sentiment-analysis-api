import pickle

class SentimentPredictor:
    def __init__(self):
        print("Loading model from disk...")
        with open("model/vectorizer.pkl", "rb") as f:
            self.vectorizer = pickle.load(f)
        with open("model/model.pkl", "rb") as f:
            self.model = pickle.load(f)
        print("Model loaded successfully!")

    def predict(self, text: str) -> dict:
        vec = self.vectorizer.transform([text])
        label = self.model.predict(vec)[0]
        confidence = round(float(max(self.model.predict_proba(vec)[0])), 4)
        return {"label": label, "confidence": confidence}

predictor = SentimentPredictor()