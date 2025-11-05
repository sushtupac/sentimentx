import os
from datasets import load_dataset
from transformers import AutoTokenizer
import argparse
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def prepare_data(model_name: str = "distilbert-base-uncased", output_dir: str = "./data", max_samples: int = 500):
    os.makedirs(output_dir, exist_ok=True)
    logger.info("Loading IMDB dataset...")
    ds = load_dataset("imdb")
    
    if max_samples:
        ds["train"] = ds["train"].select(range(max_samples))
        ds["test"] = ds["test"].select(range(max_samples//5))

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    def tokenize(batch):
        return tokenizer(batch["text"], truncation=True, padding="max_length", max_length=256)

    logger.info("Tokenizing datasets...")
    tokenized_train = ds["train"].map(tokenize, batched=True)
    tokenized_test = ds["test"].map(tokenize, batched=True)

    tokenized_train.save_to_disk(os.path.join(output_dir, "train_tokenized"))
    tokenized_test.save_to_disk(os.path.join(output_dir, "test_tokenized"))
    logger.info(" Saved tokenized datasets to %s", output_dir)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", default="distilbert-base-uncased")
    parser.add_argument("--output_dir", default="./data")
    parser.add_argument("--max_samples", type=int, default=500, help="Limit samples for quick runs")
    args = parser.parse_args()
    prepare_data(args.model_name, args.output_dir, args.max_samples)
