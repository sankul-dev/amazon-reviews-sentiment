"""Text cleaning and label creation."""
import re
import pandas as pd

# Small built-in stopword list (keeps "not", "no", "never" because they flip sentiment)
STOPWORDS = {
    "a", "an", "the", "and", "or", "is", "are", "was", "were", "it", "this", "that",
    "to", "of", "in", "on", "for", "with", "my", "i", "me", "at", "as", "be", "has",
    "have", "had", "so", "too", "very", "out", "of", "by", "from", "now", "its",
}

def clean_text(text: str) -> str:
    """lowercase -> remove URLs/HTML/punctuation/digits -> drop stopwords."""
    text = str(text).lower()
    text = re.sub(r"https?://\S+", " ", text)      # URLs
    text = re.sub(r"<[^>]+>", " ", text)            # HTML tags
    text = re.sub(r"[^a-z\s]", " ", text)           # punctuation and numbers
    words = [w for w in text.split() if w not in STOPWORDS]
    return " ".join(words)

def rating_to_label(rating: int):
    """4-5 stars = positive (1), 1-2 stars = negative (0), 3 stars = dropped (None)."""
    if rating >= 4:
        return 1
    if rating <= 2:
        return 0
    return None

def load_dataset(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.dropna(subset=["review_text", "rating"])
    df["label"] = df["rating"].astype(int).apply(rating_to_label)
    df = df.dropna(subset=["label"])                 # remove neutral reviews
    df["label"] = df["label"].astype(int)
    df["clean_text"] = df["review_text"].apply(clean_text)
    df = df[df["clean_text"].str.len() > 0]
    return df.reset_index(drop=True)
