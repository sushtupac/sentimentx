import os
import logging
import argparse
from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline
from datasets import load_from_disk
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("evaluate")

def evaluate(model_dir, data_dir="./data"):
    logger.info("Loading model and tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)

    pipe = pipeline(
        "text-classification",
        model=model,
        tokenizer=tokenizer,
        device=-1,
        truncation=True,  # Add truncation
        max_length=512,   # Ensure truncation to max length
    )

    logger.info("Loading test dataset...")
    test_ds = load_from_disk(os.path.join(data_dir, "test_tokenized"))

    texts = test_ds["text"][:50]  # Reduce further for quick testing
    labels = test_ds["label"][:50]

    preds = []
    logger.info("Running inference on test data...")
    
    for i, text in enumerate(texts):
        if i % 10 == 0:
            logger.info(f"Processed {i}/{len(texts)} samples")
        try:
            result = pipe(text, truncation=True, max_length=512)[0]
            pred = 1 if result["label"].endswith("1") else 0
            preds.append(pred)
        except Exception as e:
            logger.warning(f"Failed to process text {i}: {str(e)[:100]}...")
            # Assign a default prediction
            preds.append(0)

    if len(preds) == 0:
        logger.error("No predictions were successful!")
        return

    acc = accuracy_score(labels, preds)
    p, r, f, _ = precision_recall_fscore_support(labels, preds, average="binary")

    logger.info("Evaluation Results:")
    logger.info("Accuracy: %.4f", acc)
    logger.info("Precision: %.4f", p)
    logger.info("Recall: %.4f", r)
    logger.info("F1: %.4f", f)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", default="./model")
    parser.add_argument("--data_dir", default="./data")
    args = parser.parse_args()
    evaluate(args.model_dir, args.data_dir)
