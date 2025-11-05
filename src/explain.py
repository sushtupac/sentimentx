import logging
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from lime.lime_text import LimeTextExplainer
import numpy as np

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("explain")

class PredictorWrapper:
    def __init__(self, model_dir):
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir)
        self.model.eval()

    def predict_proba(self, texts):
        import torch
        res = []
        for t in texts:
            enc = self.tokenizer(t, truncation=True, padding=True, return_tensors="pt", max_length=512)
            with torch.no_grad():
                out = self.model(**enc)
                probs = torch.softmax(out.logits, dim=1).cpu().numpy()[0]
            res.append(probs)
        return np.array(res)

def explain_text(model_dir, text, num_features=6):
    explainer = LimeTextExplainer(class_names=["Negative", "Positive"])
    pred = PredictorWrapper(model_dir)
    exp = explainer.explain_instance(text, pred.predict_proba, num_features=num_features)
    return exp.as_list()

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", default="./model")
    parser.add_argument("--text", default="I loved this movie. It was fantastic!")
    args = parser.parse_args()
    print(explain_text(args.model_dir, args.text))
