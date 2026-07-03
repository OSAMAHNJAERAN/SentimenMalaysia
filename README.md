# 🇲🇾 SentimenMalaysia — Malaysian News Sentiment Analysis

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.5%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/Transformers-4.46%2B-yellow?logo=huggingface&logoColor=white)](https://huggingface.co/docs/transformers/index)
[![TailwindCSS](https://img.shields.io/badge/TailwindCSS-v3.0-38B2AC?logo=tailwindcss&logoColor=white)](https://tailwindcss.com/)

An end-to-end, aspect-based sentiment analysis system designed specifically for the Malaysian news landscape. Powered by a fine-tuned **DistilBERT** model, **SentimenMalaysia** extracts sentiments (Positive, Neutral, Negative), detects named entities, and isolates specific topic aspects (Economy, Politics, Society, Tech, etc.) from bilingual news headlines.

---

## 🖥️ Interactive Dashboard

The project features a beautiful, dark-themed, responsive web dashboard built with **Tailwind CSS** and **FastAPI** that demonstrates the model's capabilities in real-time.

![SentimenMalaysia Dashboard](./dashboard_screenshot.png)

---

## ✨ Features

- **🎯 3-Class Sentiment Engine:** Classifies news headlines into `negative` (0), `neutral` (1), and `positive` (2).
- **🗣️ Bilingual Support:** Specially tailored to process both English and Malay (`ms`) headlines.
- **📊 Aspect-Level Sentiment Analysis:** Categorizes sentiment across 7 target domains:
  - *Economy / Finance* (surges, ringgit, GDP, Bursa Malaysia)
  - *Politics / Governance* (reforms, policies, elections, ministers)
  - *Society / Health* (floods, relief efforts, education, safety)
  - *Technology / Innovation* (digital transformation, AI, software)
  - *Usability / Interface, Performance / Speed, and Customer Support*.
- **🔍 Named Entity Recognition (NER):** Detects Malaysian political figures (Anwar, Najib, Mahathir), institutions (BNM, MACC, Petronas), and financial metrics (currency values, percentages).
- **💡 Linguistic Signal Detection:** Identifies intensity markers, exclamation cues, all-caps emphasis, emojis, and sentiment pivot words (e.g., *but*, *however*).

---

## 📐 Project Architecture

```
SentimenMalaysia/
├── Project_Report_TNL_Final_EDITED.pdf   # Complete Project Report (PDF)
├── Project_Report_TNL_Final_EDITED.docx  # Complete Project Report (Word)
├── dashboard_screenshot.png               # Web interface screenshot
├── .gitignore                            # Excludes large binaries & cache
└── SentimenMalaysia_Submission/
    ├── Data/
    │   ├── malaysia_news_sentiment.csv   # Raw bilingual dataset
    │   ├── malaysia_news_preprocessed.csv # Post-NLP pipeline dataset
    │   ├── neutral_for_review.csv        # Flagged neutral headlines for audit
    │   └── confusion_matrix.png          # Fine-tuning evaluation matrix
    └── Source_Codes/
        ├── preprocessing_pipeline.py     # 5-Stage translation & cleaning pipeline
        ├── train_sentiment.py            # DistilBERT model training & data augmentation
        ├── api.py                        # FastAPI backend server
        ├── dashboard.html                # Interactive dark-themed web dashboard
        ├── try_model.py                  # CLI interactive testing tool
        ├── audit_sentiment.py            # Label bias auditing script
        ├── requirements_api.txt          # Production dependencies
        └── sentiment_model/              # Model configuration & tokenizer
            ├── config.json
            ├── tokenizer.json
            └── tokenizer_config.json
            # Note: model.safetensors (~268MB weights) is gitignored. Re-train to generate.
```

---

## 🔄 NLP Preprocessing & Machine Learning Pipeline

```
┌─────────────────────┐
│  Raw Dataset (CSV)  │  ← Data/malaysia_news_sentiment.csv
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│  1. Translation     │  Malay → English translation via Google Translate API
│  2. Text Cleaning   │  Lowercasing, URL removal, punctuation/digit scrubbing
│  3. Tokenization    │  NLTK Word Tokenizer (Punkt)
│  4. Stopword Filter │  Removes generic stopwords while preserving negation signals
│  5. Stemming        │  Porter Stemmer for vocabulary reduction
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│  Preprocessed CSV   │  → Data/malaysia_news_preprocessed.csv
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│  Data Augmentation  │  Easy Data Augmentation (EDA): synonym replacement & deletion
│  Tokenization       │  DistilBERT WordPiece Tokenizer (max length 128)
│  Fine-Tuning        │  distilbert-base-uncased fine-tuned for sequence classification
│  Evaluation         │  Stratified 80/20 train/test split, Early Stopping, F1 scoring
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│  sentiment_model/   │  Saved model configurations and tokenizer parameters
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│  FastAPI Backend    │  api.py (Runs on http://localhost:8000)
│  Interactive UI     │  dashboard.html serving live API diagnostics
└─────────────────────┘
```

---

## 🚀 Setup & Installation

### Prerequisites
- **Python** 3.10+
- **pip** package manager
- (Optional) **CUDA-compatible GPU** for training acceleration

### 1. Clone the Repository
```bash
git clone https://github.com/OSAMAHNJAERAN/SentimenMalaysia.git
cd SentimenMalaysia/SentimenMalaysia_Submission/Source_Codes
```

### 2. Install Dependencies
Install dependencies listed in the requirements file:
```bash
pip install -r requirements_api.txt
```

*Note: For model training and data preprocessing scripts, additional libraries are required:*
```bash
pip install pandas numpy scikit-learn matplotlib seaborn nltk deep_translator
```

---

## 💻 Usage Instructions

### 1. Preprocess the Data
To run the five-stage pipeline to translate and clean raw headlines:
```bash
python preprocessing_pipeline.py
```
This generates the `Data/malaysia_news_preprocessed.csv` file.

### 2. Train the Sentiment Model
Fine-tune the DistilBERT classifier on the preprocessed dataset:
```bash
python train_sentiment.py
```
This performs training with early stopping, generates the confusion matrix plot, and outputs the model weights `model.safetensors` inside the `sentiment_model/` folder.

> 💡 **Model Note:** Because the fine-tuned model weights (`model.safetensors`) exceed GitHub's 100 MB limit, they are not committed to this repository. You can generate them locally by running this training script.

### 3. Run the Interactive Dashboard
Start the FastAPI server:
```bash
python api.py
```
Open **http://localhost:8000** in your browser to interact with the web dashboard.

### 4. Interactive CLI Testing
Test individual headlines quickly in the console:
```bash
python try_model.py
```

### 5. Run Dataset Bias Audit
Search for bias markers in neutral-labeled headlines:
```bash
python audit_sentiment.py
```

---

## 🔌 API Reference

### Health Check
`GET /health`

*Response:*
```json
{
  "status": "ok",
  "model_loaded": true
}
```

### Analyze Sentiment
`POST /analyze`

*Request Header:* `Content-Type: application/json`  
*Request Body:*
```json
{
  "text": "Ringgit surges to one-year high as foreign investment pours in"
}
```

*Response Body:*
```json
{
  "sentiment": "positive",
  "confidence": 0.9845,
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

## 📊 Model Information

| Property | Value |
| --- | --- |
| **Base Architecture** | DistilBERT (`distilbert-base-uncased`) |
| **Parameters** | 66 Million |
| **Classification Task** | 3-Class Sentiment Analysis |
| **Input Tokenization** | WordPiece |
| **Max Sequence Length** | 128 tokens |
| **Output Labels** | `negative` (0), `neutral` (1), `positive` (2) |

---

## 📝 Author & Project Details
- **Author:** OSAMAH N JAERAN  
- **Location:** Melaka, Malaysia  
- **Course:** TNL6323-NATURAL LANGUAGE PROCESSING  
- **Institution:** Multimedia University (MMU)  
