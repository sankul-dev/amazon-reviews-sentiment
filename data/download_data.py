"""
Downloads the public Amazon Polarity dataset (Hugging Face) and saves a
balanced sample as data/amazon_reviews.csv (columns: review_text, rating).

    pip install datasets
    python data/download_data.py            # 50,000 reviews (default)
    python data/download_data.py 100000     # more reviews

The source dataset has label 1 = positive (4-5 stars) and 0 = negative (1-2 stars),
so we store rating 5 or 1 to keep the same format as sample_reviews.csv.
"""
import sys
from pathlib import Path

from datasets import load_dataset

n = int(sys.argv[1]) if len(sys.argv) > 1 else 50_000
ds = load_dataset("fancyzhx/amazon_polarity", split="train").shuffle(seed=42).select(range(n))
df = ds.to_pandas()
df["review_text"] = df["title"].fillna("") + ". " + df["content"].fillna("")
df["rating"] = df["label"].map({1: 5, 0: 1})
out = Path(__file__).parent / "amazon_reviews.csv"
df[["review_text", "rating"]].to_csv(out, index=False)
print(f"Saved {len(df)} reviews to {out}")
