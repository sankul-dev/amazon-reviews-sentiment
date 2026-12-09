"""
Builds a tiny, randomly initialised DistilBERT + WordPiece tokenizer trained on the
sample CSV, fully offline. Used only for smoke tests and CI so the whole pipeline
(fine-tune -> ONNX -> Lambda handler) can be checked without downloading anything.
It is NOT a useful model; use distilbert-base-uncased for the real one.

    python training/make_tiny_model.py   -> artifacts/tiny-base/
"""
from pathlib import Path

import pandas as pd
from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, processors, trainers
from transformers import DistilBertConfig, DistilBertForSequenceClassification, PreTrainedTokenizerFast

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "artifacts" / "tiny-base"


def main():
    texts = pd.read_csv(ROOT / "data" / "sample_reviews.csv")["review_text"].astype(str).tolist()
    special = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
    tk = Tokenizer(models.WordPiece(unk_token="[UNK]"))
    tk.normalizer = normalizers.BertNormalizer(lowercase=True)
    tk.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    tk.train_from_iterator(texts, trainers.WordPieceTrainer(vocab_size=1000, special_tokens=special))
    cls, sep = tk.token_to_id("[CLS]"), tk.token_to_id("[SEP]")
    tk.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]", pair="[CLS] $A [SEP] $B [SEP]", special_tokens=[("[CLS]", cls), ("[SEP]", sep)])

    hf_tok = PreTrainedTokenizerFast(tokenizer_object=tk, unk_token="[UNK]", pad_token="[PAD]",
                                     cls_token="[CLS]", sep_token="[SEP]", mask_token="[MASK]",
                                     model_input_names=["input_ids", "attention_mask"])
    cfg = DistilBertConfig(vocab_size=tk.get_vocab_size(), dim=64, hidden_dim=128, n_layers=2,
                           n_heads=2, max_position_embeddings=512, num_labels=2,
                           id2label={0: "negative", 1: "positive"},
                           label2id={"negative": 0, "positive": 1})
    OUT.mkdir(parents=True, exist_ok=True)
    DistilBertForSequenceClassification(cfg).save_pretrained(OUT)
    hf_tok.save_pretrained(OUT)
    print(f"tiny model saved to {OUT}")


if __name__ == "__main__":
    main()
