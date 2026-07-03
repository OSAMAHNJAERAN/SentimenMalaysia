# SentimenMalaysia — Malaysian News Sentiment Analysis

A sentiment analysis system for Malaysian news headlines, powered by a fine-tuned **DistilBERT** model. The project includes a complete NLP pipeline — from data preprocessing and model training to a live interactive dashboard served via FastAPI.

---

## Table of Contents

- [Overview](#overview)
- [Project Architecture](#project-architecture)
- [File Descriptions](#file-descriptions)
- [Setup & Installation](#setup--installation)
- [Usage](#usage)
  - [1. Data Preprocessing](#1-data-preprocessing)
  - [2. Model Training](#2-model-training)
  - [3. Running the Dashboard](#3-running-the-dashboard)
  - [4. Quick Model Test (CLI)](#4-quick-model-test-cli)
  - [5. Dataset Audit](#5-dataset-audit)
- [API Reference](#api-reference)
- [Model Details](#model-details)
- [Pipeline Stages](#pipeline-stages)
- [Dependencies](#dependencies)

---

## Overview

**SentimenMalaysia** classifies Malaysian news headlines into three sentiment categories:

| Label      | ID | Description                          |
|------------|----|--------------------------------------|
| `negative` | 0  | Headlines with negative sentiment    |
| `neutral`  | 1  | Factual or opinion-neutral headlines |
| `positive` | 2  | Headlines with positive sentiment    |

The system is tailored for the Malaysian news landscape, with built-in support for:

- **Bilingual text** — Malay (`ms`) and English (`en`) headlines
- **Malaysian entities** — politicians (Anwar, Najib, Mahathir), organisations (Petronas, BNM, Bursa Malaysia), and financial metrics (RM, %)
- **Aspect-level analysis** — Economy, Politics, Technology, Society, and more
- **Linguistic signal detection** — Emojis, pivot words, intensity markers

---

## Project Architecture

```
Source Codes/
├── preprocessing_pipeline.py   # NLP preprocessing (5 stages)
├── train_sentiment.py          # DistilBERT fine-tuning + evaluation
├── api.py                      # FastAPI server (model + dashboard)
├── dashboard.html              # Interactive web UI (dark theme)
├── try_model.py                # CLI tool for quick headline testing
├── audit_sentiment.py          # Dataset quality audit (bias detection)
├── requirements_api.txt        # Python dependencies
├── sentiment_model/            # Trained model artifacts
│   ├── config.json
│   ├── model.safetensors       # ~268 MB model weights
│   ├── tokenizer.json
│   └── tokenizer_config.json
└── README.md                   # ← You are here
```

---

## File Descriptions

| File | Purpose |
|------|---------|
| `preprocessing_pipeline.py` | Five-stage NLP pipeline: Translation (Malay→English) → Cleaning → Tokenization → Stopword Removal → Stemming |
| `train_sentiment.py` | Fine-tunes `distilbert-base-uncased` with EDA data augmentation, stratified splits, early stopping, and confusion matrix generation |
| `api.py` | FastAPI server that loads the trained model and serves the dashboard UI with real-time sentiment analysis, aspect extraction, and entity recognition |
| `dashboard.html` | Responsive dark-themed web interface built with Tailwind CSS and Material Symbols |
| `try_model.py` | Lightweight CLI script for interactively testing headlines against the model |
| `audit_sentiment.py` | Audits the raw dataset for label bias using regex-based pattern matching on neutral headlines |
| `requirements_api.txt` | Pinned dependencies for the API server |

---

## Setup & Installation

### Prerequisites

- **Python** 3.10+
- **pip** package manager
- (Optional) **CUDA-capable GPU** for faster training

### Install Dependencies

```bash
pip install -r requirements_api.txt
```

> **Note:** The `requirements_api.txt` installs the core packages needed to run the API and model inference. For training or preprocessing, you may also need:
> ```bash
> pip install scikit-learn matplotlib seaborn nltk deep_translator
> ```

---

## Usage

### 1. Data Preprocessing

Run the full NLP pipeline to clean and prepare the raw dataset:

```bash
python preprocessing_pipeline.py
```

**Pipeline stages:**

1. **Translation** — Malay headlines → English (via Google Translate)
2. **Text Cleaning** — Lowercase, remove URLs/punctuation/digits
3. **Tokenization** — NLTK Punkt word tokenizer
4. **Stopword Removal** — English stopwords (sentiment words preserved)
5. **Stemming** — Porter Stemmer

**Output:** `malaysia_news_preprocessed.csv`

---

### 2. Model Training

Fine-tune the DistilBERT classifier on the preprocessed dataset:

```bash
python train_sentiment.py
```

**Training configuration:**

| Parameter         | Value                  |
|-------------------|------------------------|
| Base model        | `distilbert-base-uncased` |
| Max sequence length | 128 tokens           |
| Batch size        | 16                     |
| Learning rate     | 2e-5                   |
| Epochs            | 5 (with early stopping) |
| Train/Test split  | 80/20 (stratified)     |
| Data augmentation | EDA (synonym replacement + random deletion) |

**Outputs:**
- `sentiment_model/` — Saved model + tokenizer
- `confusion_matrix.png` — Evaluation confusion matrix
- `embeddings_train.pt` / `embeddings_test.pt` — [CLS] embeddings

---

### 3. Running the Dashboard

Start the FastAPI server to launch the interactive web dashboard:

```bash
python api.py
```

Then open your browser at: **http://localhost:8000**

The dashboard provides:
- Real-time sentiment classification
- Confidence scores
- Aspect-level sentiment breakdown
- Named entity recognition (Malaysian entities)
- Linguistic signal analysis (emojis, pivots, intensity)

---

### 4. Quick Model Test (CLI)

Test individual headlines interactively from the command line:

```bash
python try_model.py
```

```
=======================================================
Try the Sentiment Model — type headlines or 'quit'
=======================================================

Headline > Ringgit surges to one-year high
  Sentiment: POSITIVE  (confidence: 0.9876)

Headline > Floods displace thousands in Kelantan
  Sentiment: NEGATIVE  (confidence: 0.9543)

Headline > quit
```

---

### 5. Dataset Audit

Check the raw dataset for potential label bias in neutral headlines:

```bash
python audit_sentiment.py
```

**Output:** `neutral_for_review.csv` — Neutral headlines flagged as potentially biased.

---

## API Reference

### `GET /`

Serves the interactive dashboard HTML page.

### `GET /health`

Health check endpoint.

**Response:**
```json
{
  "status": "ok",
  "model_loaded": true
}
```

### `POST /analyze`

Analyze a text for sentiment, aspects, entities, and linguistic signals.

**Request body:**
```json
{
  "text": "Ringgit surges to one-year high as foreign investment pours in"
}
```

**Response:**
```json
{
  "sentiment": "positive",
  "confidence": 0.9876,
  "aspects": [
    {
      "aspect": "Economy / Finance",
      "sentiment": "positive",
      "score": 85,
      "keywords": ["investment", "surge"]
    }
  ],
  "entities": [
    { "entity": "Ringgit", "label": "METRIC" }
  ],
  "linguistic_signals": {
    "emojis": [],
    "pivots": [],
    "intensity": "low",
    "exclamation_count": 0,
    "all_caps_count": 0
  },
  "signals": [
    { "type": "intensity", "value": "LOW", "label": "INTENSITY" }
  ]
}
```

---

## Model Details

| Property | Value |
|----------|-------|
| Architecture | DistilBERT (66M parameters) |
| Base model | `distilbert-base-uncased` |
| Task | 3-class sequence classification |
| Labels | `negative` (0), `neutral` (1), `positive` (2) |
| Model format | SafeTensors (`model.safetensors`, ~268 MB) |
| Tokenizer | WordPiece (30k vocabulary) |
| Max input length | 128 tokens |

---

## Pipeline Stages

```
┌─────────────────────┐
│  Raw Dataset (CSV)  │  ← malaysia_news_sentiment.csv
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│  1. Translation     │  Malay → English (deep_translator)
│  2. Text Cleaning   │  Lowercase, remove URLs/punct/digits
│  3. Tokenization    │  NLTK Punkt word tokenizer
│  4. Stopword Filter │  English stopwords (keep negations)
│  5. Stemming        │  Porter Stemmer
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│  Preprocessed CSV   │  → malaysia_news_preprocessed.csv
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│  Data Augmentation  │  EDA: synonym replacement + deletion
│  Tokenization       │  DistilBERT WordPiece (128 tokens)
│  Fine-Tuning        │  3-class classification (5 epochs)
│  Evaluation         │  Accuracy, F1, confusion matrix
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│  sentiment_model/   │  Saved model + tokenizer
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│  FastAPI Server     │  api.py → http://localhost:8000
│  Dashboard UI       │  dashboard.html (dark theme)
│  REST API           │  /analyze, /health
└─────────────────────┘
```

---

## Dependencies

| Package        | Version  | Purpose                           |
|----------------|----------|-----------------------------------|
| `fastapi`      | 0.115.0  | Web framework for the API server  |
| `uvicorn`      | 0.30.6   | ASGI server to run FastAPI        |
| `torch`        | 2.5.1    | PyTorch deep learning framework   |
| `transformers` | 4.46.0   | Hugging Face DistilBERT model     |
| `pydantic`     | 2.9.2    | Data validation for FastAPI       |

**Additional (for preprocessing/training):**

| Package           | Purpose                          |
|-------------------|----------------------------------|
| `nltk`            | Tokenization, stopwords, stemming|
| `deep_translator` | Google Translate (Malay→English) |
| `scikit-learn`    | Train/test split, metrics        |
| `matplotlib`      | Confusion matrix plotting        |
| `seaborn`         | Heatmap visualisation            |
| `pandas`          | DataFrame operations             |
| `numpy`           | Numerical operations             |

---

> **Author:** [Student Name]  
> **Project:** Malaysian News Sentiment Analysis  
> **Course:** [Course Code/Name]
