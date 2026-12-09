"""
Fine-tunes a transformer (default: DistilBERT) for binary review sentiment.

Data sources (pick one):
    --hf-dataset fancyzhx/amazon_polarity      real Amazon reviews from Hugging Face (needs internet)
    --csv data/amazon_reviews.csv     any CSV with columns review_text, rating (1-5)

Examples:
    # on Google Colab (free T4 GPU, ~15-20 min)
    python training/finetune.py --hf-dataset fancyzhx/amazon_polarity --train-size 40000 --epochs 2

    # quick CPU smoke run on the bundled sample data
    python training/finetune.py --csv data/sample_reviews.csv --model artifacts/tiny-base --epochs 1

Output: artifacts/finetuned/ (HF model + tokenizer) and artifacts/finetuned/metrics.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from datasets import Dataset, DatasetDict, load_dataset
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          DataCollatorWithPadding, Trainer, TrainingArguments, set_seed)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from preprocess import rating_to_label  # noqa: E402  (same 4-5 / 1-2 star rule as v1)

ID2LABEL = {0: "negative", 1: "positive"}
LABEL2ID = {v: k for k, v in ID2LABEL.items()}


def parse_args():
    p = argparse.ArgumentParser()
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--hf-dataset", help="Hugging Face dataset name, e.g. fancyzhx/amazon_polarity")
    src.add_argument("--csv", help="CSV with review_text,rating columns")
    p.add_argument("--model", default="distilbert-base-uncased")
    p.add_argument("--train-size", type=int, default=40_000)
    p.add_argument("--eval-size", type=int, default=5_000)
    p.add_argument("--max-length", type=int, default=256)
    p.add_argument("--epochs", type=float, default=2)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default=str(ROOT / "artifacts" / "finetuned"))
    return p.parse_args()


DATASET_ALIASES = {"amazon_polarity": "fancyzhx/amazon_polarity"}


def load_data(args) -> DatasetDict:
    if args.hf_dataset:
        args.hf_dataset = DATASET_ALIASES.get(args.hf_dataset, args.hf_dataset)
        # amazon_polarity: label 1 = 4-5 stars, 0 = 1-2 stars (3-star reviews are not included)
        train = load_dataset(args.hf_dataset, split="train").shuffle(seed=args.seed)
        test = load_dataset(args.hf_dataset, split="test").shuffle(seed=args.seed)
        train = train.select(range(min(args.train_size, len(train))))
        test = test.select(range(min(args.eval_size, len(test))))

        def join(b):
            return {"text": [f"{t}. {c}" for t, c in zip(b["title"], b["content"])]}
        train = train.map(join, batched=True).select_columns(["text", "label"])
        test = test.map(join, batched=True).select_columns(["text", "label"])
        return DatasetDict(train=train, test=test)

    df = pd.read_csv(args.csv).dropna(subset=["review_text", "rating"])
    df["label"] = df["rating"].astype(int).apply(rating_to_label)
    df = df.dropna(subset=["label"]).astype({"label": int})
    df = df.rename(columns={"review_text": "text"})[["text", "label"]]
    ds = Dataset.from_pandas(df, preserve_index=False).shuffle(seed=args.seed)
    split = ds.train_test_split(test_size=0.2, seed=args.seed, stratify_by_column=None)
    return DatasetDict(train=split["train"].select(range(min(args.train_size, len(split["train"])))),
                       test=split["test"].select(range(min(args.eval_size, len(split["test"])))))


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    p, r, f1, _ = precision_recall_fscore_support(labels, preds, average="binary")
    return {"accuracy": accuracy_score(labels, preds), "f1": f1, "precision": p, "recall": r}


def main():
    args = parse_args()
    set_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    data = load_data(args)
    print(f"train={len(data['train'])}  test={len(data['test'])}")

    tok = AutoTokenizer.from_pretrained(args.model)
    data = data.map(lambda b: tok(b["text"], truncation=True, max_length=args.max_length),
                    batched=True, remove_columns=["text"])

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=2, id2label=ID2LABEL, label2id=LABEL2ID)

    targs = TrainingArguments(
        output_dir=str(out / "checkpoints"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size * 2,
        learning_rate=args.lr,
        weight_decay=0.01,
        **_warmup_kwargs(0.06),
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        fp16=_has_cuda(),
        logging_steps=50,
        report_to=[],
        seed=args.seed,
    )
    trainer = Trainer(model=model, args=targs, train_dataset=data["train"],
                      eval_dataset=data["test"], data_collator=DataCollatorWithPadding(tok),
                      compute_metrics=compute_metrics)
    t0 = time.time()
    trainer.train()
    train_secs = time.time() - t0
    metrics = trainer.evaluate()

    trainer.save_model(str(out))
    tok.save_pretrained(str(out))
    summary = {
        "base_model": args.model,
        "data": args.hf_dataset or args.csv,
        "train_size": len(data["train"]),
        "eval_size": len(data["test"]),
        "max_length": args.max_length,
        "epochs": args.epochs,
        "train_seconds": round(train_secs, 1),
        "eval": {k.replace("eval_", ""): round(float(v), 4) for k, v in metrics.items()
                 if k in ("eval_accuracy", "eval_f1", "eval_precision", "eval_recall", "eval_loss")},
    }
    (out / "metrics.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


def _warmup_kwargs(ratio):
    # transformers 5 folded warmup_ratio into warmup_steps (float = ratio); 4.x has warmup_ratio
    import inspect
    params = inspect.signature(TrainingArguments.__init__).parameters
    return {"warmup_ratio": ratio} if "warmup_ratio" in params else {"warmup_steps": ratio}


def _has_cuda():
    import torch
    return torch.cuda.is_available()


if __name__ == "__main__":
    main()
