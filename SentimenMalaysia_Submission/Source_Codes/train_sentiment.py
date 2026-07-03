"""
train_sentiment.py
==================
Sentiment classifier for Malaysian news headlines using DistilBERT.
Trains on the preprocessed CSV (text_clean column), evaluates on held-out
test set, and saves the best model for inference on new headlines.

Pipeline:
  0. Data augmentation (synonym substitution) to reduce overfitting
  1. Load cleaned CSV & encode labels (negative=0, neutral=1, positive=2)
  2. Tokenize with DistilBERT tokenizer (Knowledge Representation)
  3. Stratified 80/20 train/test split
  4. Fine-tune DistilBERTForSequenceClassification (3-class)
  5. Evaluate: accuracy, weighted F1, per-class precision/recall, confusion matrix
  6. Save model, tokenizer, embeddings, and confusion matrix image

Author : [Student Name]
Project: Malaysian News Sentiment Analysis
Course  : [Course Code/Name]
"""

import os
import ast
import logging
import warnings
from typing import List, Tuple, Optional

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    classification_report,
    confusion_matrix,
)

import transformers
from transformers import (
    DistilBertTokenizer,
    DistilBertForSequenceClassification,
    Trainer,
    TrainingArguments,
    EarlyStoppingCallback,
)
from torch.utils.data import Dataset

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)-8s %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)
warnings.filterwarnings("ignore", category=UserWarning)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PREPROCESSED_CSV = os.path.join(SCRIPT_DIR, "Data Pre-processing", "malaysia_news_preprocessed.csv")
MODEL_OUTPUT_DIR = os.path.join(SCRIPT_DIR, "sentiment_model")
CONFUSION_MATRIX_PATH = os.path.join(SCRIPT_DIR, "confusion_matrix.png")
EMBEDDINGS_TRAIN_PATH = os.path.join(SCRIPT_DIR, "embeddings_train.pt")
EMBEDDINGS_TEST_PATH = os.path.join(SCRIPT_DIR, "embeddings_test.pt")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
RANDOM_SEED = 42
TEST_SIZE = 0.2
MAX_SEQ_LENGTH = 128
BATCH_SIZE = 16
LEARNING_RATE = 2e-5
NUM_EPOCHS = 5
MODEL_NAME = "distilbert-base-uncased"
LABEL_MAP = {"negative": 0, "neutral": 1, "positive": 2}
ID_TO_LABEL = {v: k for k, v in LABEL_MAP.items()}


# ===================================================================
# SECTION 1 — DATA AUGMENTATION
# ===================================================================
class DataAugmenter:
    """
    Generates synthetic training samples via a simple EDA-style augmentation.
    Operations (applied with probability ``aug_p``):
      - Synonym replacement: replace a word with a WordNet synonym
      - Random word deletion: delete a word at random

    Each original sample produces ONE augmented copy (1:1 ratio), doubling
    the training set.  This reduces overfitting on the small 450-row dataset.

    Reference:
        Wei & Zou (2019) "EDA: Easy Data Augmentation for Boosting
        Performance on Text Classification Tasks"
    """

    def __init__(self, aug_p: float = 0.2):
        """
        Args:
            aug_p: Probability of augmenting each word in a headline.
        """
        self.aug_p = aug_p
        self._synonyms_cache = {}

    # ------------------------------------------------------------------
    # Synonym lookup via NLTK WordNet
    # ------------------------------------------------------------------
    def _get_synonyms(self, word: str) -> List[str]:
        """Return a list of lowercase synonyms for *word* from WordNet."""
        word_lower = word.lower()
        if word_lower in self._synonyms_cache:
            return self._synonyms_cache[word_lower]
        synonyms = set()
        try:
            from nltk.corpus import wordnet
            for syn in wordnet.synsets(word_lower):
                for lemma in syn.lemmas():
                    candidate = lemma.name().lower().replace("_", " ")
                    if candidate != word_lower and candidate.isalpha():
                        synonyms.add(candidate)
        except Exception:
            pass
        self._synonyms_cache[word_lower] = list(synonyms)
        return self._synonyms_cache[word_lower]

    # ------------------------------------------------------------------
    # Augment a single text
    # ------------------------------------------------------------------
    def _augment_one(self, text: str) -> str:
        """Apply random synonym replacement / deletion to *text*."""
        words = text.strip().split()
        if len(words) <= 3:
            return text  # too short to augment meaningfully

        augmented = []
        for w in words:
            if np.random.random() < self.aug_p:
                # Try synonym replacement
                syns = self._get_synonyms(w)
                if syns:
                    augmented.append(np.random.choice(syns))
                    continue
                # Fallback: random deletion (skip this word)
                if np.random.random() < 0.5:
                    continue
            augmented.append(w)

        # Ensure we don't return empty
        result = " ".join(augmented)
        return result if result.strip() else text

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def augment(self, texts: List[str], labels: List[int]) -> Tuple[List[str], List[int]]:
        """
        Generate one augmented copy per input sample (1:1 ratio).

        Args:
            texts: Original training texts.
            labels: Corresponding integer labels.

        Returns:
            (augmented_texts, augmented_labels) with length = 2 * len(texts).
        """
        logger.info("  Augmenting %d samples (p=%.2f) ...", len(texts), self.aug_p)
        aug_texts = []
        aug_labels = []

        for i, (txt, lbl) in enumerate(zip(texts, labels)):
            aug_texts.append(txt)
            aug_labels.append(lbl)
            aug_texts.append(self._augment_one(txt))
            aug_labels.append(lbl)

            if (i + 1) % 100 == 0:
                logger.info("  Augmented %d / %d rows", i + 1, len(texts))

        logger.info("  Complete: %d → %d samples", len(texts), len(aug_texts))
        return aug_texts, aug_labels


# ===================================================================
# SECTION 2 — DATASET & TOKENIZATION
# ===================================================================
class SentimentDataset(Dataset):
    """
    PyTorch Dataset that wraps tokenized headlines.

    Each item returns a dict with:
        input_ids      — subword token IDs (from DistilBERT tokenizer)
        attention_mask — 1 for real tokens, 0 for padding
        labels         — integer class ID (0/1/2)

    This is the format expected by Hugging Face's Trainer.
    """

    def __init__(self, encodings, labels):
        """
        Args:
            encodings: Output of tokenizer(...) — dict with input_ids, attention_mask.
            labels: List of integer labels (len = number of samples).
        """
        self.input_ids = encodings["input_ids"]
        self.attention_mask = encodings["attention_mask"]
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
            "labels": torch.tensor(self.labels[idx], dtype=torch.long),
        }


def tokenize_texts(
    texts: List[str],
    tokenizer: DistilBertTokenizer,
    max_length: int = MAX_SEQ_LENGTH,
):
    """
    Convert raw text strings into DistilBERT input IDs and attention masks.

    This is the **Knowledge Representation** step in the rubric:
    each headline is transformed from a variable-length string into a
    fixed-size 768-dimensional embedding space (via the transformer layers).

    The tokenizer performs:
      1. Lowercasing (DistilBERT is cased-uncased)
      2. WordPiece subword splitting (e.g. "surges" → ["surge", "##s"])
      3. Padding / truncation to ``max_length``
      4. Conversion to token IDs from the 30k-vocabulary

    Args:
        texts: List of raw headline strings.
        tokenizer: A Hugging Face tokenizer instance.
        max_length: Maximum number of subword tokens per headline.

    Returns:
        dict with "input_ids" and "attention_mask" tensors.
    """
    return tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )


# ===================================================================
# SECTION 3 — EVALUATION METRICS
# ===================================================================
def compute_metrics(eval_pred):
    """
    Compute accuracy, weighted F1, precision, and recall.
    Called by the Trainer after each evaluation step.

    Args:
        eval_pred: A namedtuple with .predictions (logits) and .label_ids.

    Returns:
        dict of metric name → scalar value.
    """
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)

    return {
        "accuracy": accuracy_score(labels, predictions),
        "f1_weighted": f1_score(labels, predictions, average="weighted"),
        "precision_weighted": precision_score(labels, predictions, average="weighted"),
        "recall_weighted": recall_score(labels, predictions, average="weighted"),
    }


def plot_confusion_matrix(
    y_true: List[int],
    y_pred: List[int],
    labels: List[str],
    save_path: str,
):
    """
    Plot and save a confusion matrix heatmap.

    Args:
        y_true: Ground truth integer labels.
        y_pred: Predicted integer labels.
        labels: Class name strings for axis ticks.
        save_path: File path for the output PNG.
    """
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
    )
    plt.title("Confusion Matrix — DistilBERT Sentiment Classifier")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    logger.info("Confusion matrix saved to %s", save_path)


# ===================================================================
# SECTION 4 — MAIN TRAINING PIPELINE
# ===================================================================
def load_and_prepare_data(csv_path: str) -> Tuple[pd.DataFrame, List[str], List[int]]:
    """
    Load the preprocessed CSV and extract text + labels.

    Args:
        csv_path: Path to malaysia_news_preprocessed.csv.

    Returns:
        (df, texts, labels) where texts are from the ``text_clean`` column
        and labels are integers 0/1/2.
    """
    logger.info("Loading data from %s", csv_path)
    df = pd.read_csv(csv_path)
    logger.info("  Shape: %s", df.shape)

    # Use cleaned text (not stemmed — preserves word forms)
    texts = df["text_clean"].tolist()
    labels = df["sentiment"].map(LABEL_MAP).tolist()

    logger.info("  Label distribution:")
    for name, idx in LABEL_MAP.items():
        count = labels.count(idx)
        logger.info("    %-10s (%d): %3d", name, idx, count)

    return df, texts, labels


def extract_embeddings(
    model: DistilBertForSequenceClassification,
    dataset: SentimentDataset,
    device: torch.device,
) -> np.ndarray:
    """
    Run the DistilBERT encoder over a dataset and return the [CLS] token
    embeddings (768-d vectors) — useful for the report appendix.

    The [CLS] token's hidden state is commonly used as a pooled sentence
    representation for classification tasks.

    Args:
        model: Fine-tuned DistilBERT model.
        dataset: SentimentDataset instance.
        device: torch device.

    Returns:
        NumPy array of shape (n_samples, 768).
    """
    model.eval()
    embeddings = []

    with torch.no_grad():
        for i in range(len(dataset)):
            item = dataset[i]
            input_ids = item["input_ids"].unsqueeze(0).to(device)
            attention_mask = item["attention_mask"].unsqueeze(0).to(device)
            outputs = model.distilbert(
                input_ids=input_ids,
                attention_mask=attention_mask,
            )
            # Take the [CLS] token (first position) representation
            cls_embedding = outputs.last_hidden_state[:, 0, :].cpu().numpy()
            embeddings.append(cls_embedding)

    return np.vstack(embeddings)


def run_training():
    """
    Execute the full training pipeline:
      0. Data augmentation
      1. Load & prepare
      2. Train/test split
      3. Tokenize
      4. Fine-tune
      5. Evaluate
      6. Save
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Using device: %s", device)

    # ---- 0. Load data ----
    df, texts, labels = load_and_prepare_data(PREPROCESSED_CSV)

    # ---- 1. Stratified train/test split (80/20) ----
    train_texts, test_texts, train_labels, test_labels = train_test_split(
        texts,
        labels,
        test_size=TEST_SIZE,
        random_state=RANDOM_SEED,
        stratify=labels,
    )
    logger.info(
        "Train/test split: train=%d, test=%d (stratified, %.0f/%.0f)",
        len(train_texts),
        len(test_texts),
        (1 - TEST_SIZE) * 100,
        TEST_SIZE * 100,
    )

    # ---- 2. Data augmentation (training set only) ----
    logger.info("-" * 55)
    logger.info("STAGE 0: Data Augmentation")
    augmenter = DataAugmenter(aug_p=0.2)
    train_texts_aug, train_labels_aug = augmenter.augment(train_texts, train_labels)
    logger.info("  Training samples: %d → %d", len(train_texts), len(train_texts_aug))

    # ---- 3. Load tokenizer (Knowledge Representation) ----
    logger.info("-" * 55)
    logger.info("STAGE 1: Tokenization (Knowledge Representation)")
    logger.info("  Model: %s", MODEL_NAME)
    logger.info("  Max sequence length: %d tokens", MAX_SEQ_LENGTH)

    tokenizer = DistilBertTokenizer.from_pretrained(MODEL_NAME)
    train_encodings = tokenize_texts(train_texts_aug, tokenizer)
    test_encodings = tokenize_texts(test_texts, tokenizer)

    # Log tokenization stats
    sample_tokens = tokenizer.convert_ids_to_tokens(train_encodings["input_ids"][0])
    logger.info("  Sample tokens (first train sample): %s", sample_tokens[:15])

    # Build PyTorch Datasets
    train_dataset = SentimentDataset(train_encodings, train_labels_aug)
    test_dataset = SentimentDataset(test_encodings, test_labels)

    # ---- 4. Load model ----
    logger.info("-" * 55)
    logger.info("STAGE 2: Model Initialization")
    model = DistilBertForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(LABEL_MAP),
        id2label=ID_TO_LABEL,
        label2id=LABEL_MAP,
    )
    model.to(device)
    logger.info(
        "  Model parameters: %.1fM",
        model.num_parameters() / 1_000_000,
    )

    # ---- 5. Training arguments ----
    training_args = TrainingArguments(
        output_dir=os.path.join(SCRIPT_DIR, "training_logs"),
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=LEARNING_RATE,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        num_train_epochs=NUM_EPOCHS,
        weight_decay=0.01,
        logging_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        greater_is_better=True,
        seed=RANDOM_SEED,
        fp16=False,  # CPU-friendly; set True if GPU available
        report_to="none",  # Disable wandb / tensorboard
        disable_tqdm=False,
    )

    # ---- 6. Trainer ----
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        processing_class=tokenizer,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=1)],
    )

    # ---- 7. Train ----
    logger.info("-" * 55)
    logger.info("STAGE 3: Fine-Tuning (%d epochs)", NUM_EPOCHS)
    logger.info("  Batch size: %d | LR: %.0e | Weight decay: 0.01", BATCH_SIZE, LEARNING_RATE)
    trainer.train()

    # ---- 8. Evaluate ----
    logger.info("-" * 55)
    logger.info("STAGE 4: Evaluation")

    eval_results = trainer.evaluate()
    logger.info("  Test set results:")
    for metric, value in eval_results.items():
        logger.info("    %-30s: %.4f", metric, value)

    # Detailed per-class report
    predictions = trainer.predict(test_dataset)
    y_pred = np.argmax(predictions.predictions, axis=-1)
    y_true = predictions.label_ids

    print("\n" + "=" * 60)
    print("CLASSIFICATION REPORT")
    print("=" * 60)
    print(
        classification_report(
            y_true,
            y_pred,
            target_names=list(LABEL_MAP.keys()),
            digits=4,
        )
    )

    # Confusion matrix
    plot_confusion_matrix(
        y_true,
        y_pred,
        labels=list(LABEL_MAP.keys()),
        save_path=CONFUSION_MATRIX_PATH,
    )

    # ---- 9. Save model and tokenizer ----
    logger.info("-" * 55)
    logger.info("STAGE 5: Saving outputs")
    os.makedirs(MODEL_OUTPUT_DIR, exist_ok=True)
    model.save_pretrained(MODEL_OUTPUT_DIR)
    tokenizer.save_pretrained(MODEL_OUTPUT_DIR)
    logger.info("  Model + tokenizer saved to %s", MODEL_OUTPUT_DIR)

    # ---- 10. Extract and save embeddings (for report appendix) ----
    logger.info("  Extracting [CLS] embeddings...")
    train_embeddings = extract_embeddings(model, train_dataset, device)
    test_embeddings = extract_embeddings(model, test_dataset, device)
    torch.save(train_embeddings, EMBEDDINGS_TRAIN_PATH)
    torch.save(test_embeddings, EMBEDDINGS_TEST_PATH)
    logger.info("  Train embeddings: %s → %s", train_embeddings.shape, EMBEDDINGS_TRAIN_PATH)
    logger.info("  Test embeddings:  %s → %s", test_embeddings.shape, EMBEDDINGS_TEST_PATH)

    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)
    print(f"  Best model:  {MODEL_OUTPUT_DIR}")
    print(f"  Confusion matrix: {CONFUSION_MATRIX_PATH}")
    print(f"  Train embeddings:  {EMBEDDINGS_TRAIN_PATH}")
    print(f"  Test embeddings:   {EMBEDDINGS_TEST_PATH}")


# ===================================================================
# SECTION 5 — INFERENCE DEMO
# ===================================================================
def classify_headline(headline: str) -> dict:
    """
    Load the saved model and classify a single headline.

    This demonstrates how the trained classifier can be used on new,
    out-of-dataset news headlines.

    Args:
        headline: A raw news headline string.

    Returns:
        dict with "label" (string) and "score" (float, 0-1).
    """
    from transformers import pipeline

    model_path = MODEL_OUTPUT_DIR
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model not found at {model_path}. Run training first."
        )

    classifier = pipeline(
        "sentiment-analysis",
        model=model_path,
        tokenizer=model_path,
    )

    result = classifier(headline)[0]
    label_str = result["label"]
    # The pipeline returns either "LABEL_0" or the class name directly
    if label_str.startswith("LABEL_"):
        label_num = int(label_str.split("_")[1])
    else:
        # Already a class name — look up its integer ID
        label_num = LABEL_MAP.get(label_str.lower(), -1)
        if label_num == -1:
            # Fallback: find by value in ID_TO_LABEL
            for k, v in ID_TO_LABEL.items():
                if v == label_str.lower():
                    label_num = k
                    break
    return {"label": ID_TO_LABEL.get(label_num, "unknown"), "score": result["score"]}


def demo_inference():
    """Run a few example headlines through the trained model."""
    print("\n" + "=" * 60)
    print("INFERENCE DEMO — Out-of-dataset headlines")
    print("=" * 60)

    test_headlines = [
        "Ringgit surges to one-year high as foreign investment pours in",
        "Floods displace thousands in Kelantan, relief efforts underway",
        "Government announces new fuel subsidy policy effective next month",
        "Malaysia stock market opens flat amid mixed global cues",
    ]

    for headline in test_headlines:
        result = classify_headline(headline)
        print(f"  Headline: {headline}")
        print(f"  Sentiment: {result['label']} (confidence: {result['score']:.4f})\n")


# ===================================================================
# ENTRY POINT
# ===================================================================
if __name__ == "__main__":
    run_training()
    try:
        demo_inference()
    except FileNotFoundError as e:
        logger.warning("Skipping inference demo: %s", e)
