"""
try_model.py
Load the trained sentiment model and classify any headline.
"""

import os
from transformers import pipeline

MODEL_DIR = os.path.join(os.path.dirname(__file__), "sentiment_model")
LABEL_MAP = {"negative": 0, "neutral": 1, "positive": 2}
ID_TO_LABEL = {0: "negative", 1: "neutral", 2: "positive"}

classifier = pipeline(
    "sentiment-analysis",
    model=MODEL_DIR,
    tokenizer=MODEL_DIR,
)


def classify(headline: str) -> dict:
    result = classifier(headline)[0]
    label_str = result["label"]
    if label_str.startswith("LABEL_"):
        label_num = int(label_str.split("_")[1])
    else:
        label_num = LABEL_MAP.get(label_str.lower(), -1)
        if label_num == -1:
            for k, v in ID_TO_LABEL.items():
                if v == label_str.lower():
                    label_num = k
                    break
    return {"label": ID_TO_LABEL.get(label_num, "unknown"), "score": result["score"]}


if __name__ == "__main__":
    print("=" * 55)
    print("Try the Sentiment Model — type headlines or 'quit'")
    print("=" * 55)
    while True:
        h = input("\nHeadline > ").strip()
        if h.lower() in ("quit", "exit", "q"):
            break
        if not h:
            continue
        r = classify(h)
        print(f"  Sentiment: {r['label'].upper()}  (confidence: {r['score']:.4f})")
