import os
import argparse
import logging
from transformers import AutoModelForSequenceClassification, TrainingArguments, Trainer, AutoTokenizer
from datasets import load_from_disk
import numpy as np
from sklearn.metrics import accuracy_score, f1_score

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("train")

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    
    # Calculate metrics manually
    accuracy = accuracy_score(labels, preds)
    f1 = f1_score(labels, preds, average='binary')
    
    return {"accuracy": accuracy, "f1": f1}

def train(model_name, data_dir, output_dir, epochs=1, batch_size=8, lr=2e-5):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    train_ds = load_from_disk(os.path.join(data_dir, "train_tokenized"))
    test_ds = load_from_disk(os.path.join(data_dir, "test_tokenized"))

    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)

    training_args = TrainingArguments(
        output_dir=output_dir,
        eval_strategy="epoch",
        save_strategy="epoch",
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        learning_rate=lr,
        logging_steps=10,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        save_total_limit=1
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=test_ds,
        tokenizer=tokenizer,
        compute_metrics=compute_metrics
    )

    logger.info("Starting training...")
    trainer.train()
    
    logger.info("Training finished. Saving model to %s", output_dir)
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", default="distilbert-base-uncased")
    parser.add_argument("--data_dir", default="./data")
    parser.add_argument("--output_dir", default="./model")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-5)
    args = parser.parse_args()
    train(args.model_name, args.data_dir, args.output_dir, args.epochs, args.batch_size, args.lr)
