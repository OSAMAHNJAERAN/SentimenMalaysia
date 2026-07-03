"""
preprocessing_pipeline.py
=========================
NLP Pre-processing Pipeline for Malaysian News Sentiment Dataset.
Unifies mixed English/Malay text, cleans, tokenizes, removes stopwords,
and stems — producing a ready-to-use corpus for sentiment analysis.

Pipeline stages (executed sequentially):
  1. Translation   — Malay (ms) → English via Google Translate
  2. Text Cleaning — lowercase, remove URLs, punctuation, digits
  3. Tokenization  — word-level split using NLTK's Punkt tokenizer
  4. Stopword Removal — filter English stopwords from NLTK corpus
  5. Stemming      — Porter Stemmer for English

Each stage is a self-contained class so stages can be used independently
or swapped (e.g. replace Porter with Lancaster Stemmer).

Author : [Student Name]
Project: Malaysian News Sentiment Analysis
Course  : [Course Code/Name]
"""

import os
import re
import logging
import warnings
from typing import List, Optional

import pandas as pd
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# ---------------------------------------------------------------------------
# Logging configuration
# ---------------------------------------------------------------------------
# Logs show what the pipeline is doing at each step.  Useful for both the
# terminal during development and for inclusion in the user manual appendix.
logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)-8s %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.dirname(SCRIPT_DIR)  # parent directory (Dataset NLP root)
INPUT_CSV = os.path.join(DATASET_DIR, "Data Collection", "malaysia_news_sentiment.csv")
OUTPUT_CSV = os.path.join(SCRIPT_DIR, "malaysia_news_preprocessed.csv")

# ---------------------------------------------------------------------------
# Stage 1 — Translation (Malay → English)
# ---------------------------------------------------------------------------
class TranslationPipeline:
    """
    Translates Malay-language news headlines to English using Google Translate
    (via the lightweight ``deep_translator`` library).

    Only rows where ``language == 'ms'`` are sent for translation.  English
    rows pass through unchanged.  If the translation service is unavailable
    (e.g. no internet), a warning is logged and the original text is kept —
    the pipeline does **not** abort.

    Usage example::

        tp = TranslationPipeline()
        translated = tp.translate_text("KDNK Malaysia atasi jangkaan")
        # returns: "Malaysia's GDP exceeds expectations"
    """

    def __init__(self, source_lang: str = "ms", target_lang: str = "en"):
        """
        Args:
            source_lang: ISO 639-1 code of the source language (default 'ms').
            target_lang: ISO 639-1 code of the target language (default 'en').
        """
        self.source_lang = source_lang
        self.target_lang = target_lang
        self._translator = None  # lazy-import to avoid crash if not installed

    # ------------------------------------------------------------------
    # Internal helper — lazy-loads the translator so the class can be
    # instantiated even if deep_translator is not installed.
    # ------------------------------------------------------------------
    def _get_translator(self):
        """Return a cached Google Translate instance, importing on first call."""
        if self._translator is None:
            try:
                from deep_translator import GoogleTranslator
                self._translator = GoogleTranslator(
                    source=self.source_lang, target=self.target_lang
                )
            except ImportError:
                raise ImportError(
                    "deep_translator is required for translation. "
                    "Install it with: pip install deep_translator"
                )
        return self._translator

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def translate_text(self, text: str) -> str:
        """
        Translate a single string from source_lang to target_lang.

        Args:
            text: The text to translate.

        Returns:
            Translated string.  If translation fails for any reason,
            the original text is returned and a warning is logged.
        """
        if not isinstance(text, str) or not text.strip():
            # Empty or non-string input → return as-is
            return text if isinstance(text, str) else ""

        try:
            translator = self._get_translator()
            result = translator.translate(text.strip())
            # deep_translator may return None on empty translation
            return result if result else text.strip()
        except Exception as exc:
            logger.warning("Translation failed for '%s ...': %s", text[:50], exc)
            return text.strip()

    def translate_dataframe(
        self,
        df: pd.DataFrame,
        text_column: str = "text",
        lang_column: str = "language",
        target_column: str = "text_en",
    ) -> pd.DataFrame:
        """
        Add a translated column to a DataFrame.  Rows whose language is
        already English are copied verbatim; Malay rows are translated.

        Args:
            df: Input DataFrame.
            text_column: Name of the column containing raw text.
            lang_column: Name of the column with language codes ('en'/'ms').
            target_column: Name for the new translated column.

        Returns:
            DataFrame with the new ``target_column`` added.
        """
        logger.info("Stage 1 — Translation (%s → %s)", self.source_lang, self.target_lang)

        # Work on a copy to avoid mutating the caller's DataFrame
        result_df = df.copy()

        # Count Malay rows for the progress log
        ms_mask = result_df[lang_column] == "ms"
        en_mask = result_df[lang_column] == "en"
        logger.info("  English rows (copied): %d", en_mask.sum())
        logger.info("  Malay rows (translate): %d", ms_mask.sum())

        # English rows: just copy the original text
        result_df.loc[en_mask, target_column] = result_df.loc[en_mask, text_column]

        # Malay rows: translate one-by-one with a progress indicator
        ms_indices = result_df.index[ms_mask].tolist()
        for idx, row_idx in enumerate(ms_indices, start=1):
            original = result_df.at[row_idx, text_column]
            translated = self.translate_text(original)
            result_df.at[row_idx, target_column] = translated
            if idx % 10 == 0 or idx == len(ms_indices):
                logger.info("  Translated %d / %d Malay rows", idx, len(ms_indices))

        logger.info("  Translation complete — column '%s' added", target_column)
        return result_df


# ---------------------------------------------------------------------------
# Stage 2 — Text Cleaning
# ---------------------------------------------------------------------------
class TextCleaner:
    """
    Cleans raw text by:
      1. Converting to lowercase.
      2. Removing URLs (http, https, ftp, www).
      3. Removing punctuation and symbols (keeps only letters, spaces).
      4. Removing digit characters.
      5. Collapsing multiple spaces into a single space and stripping edges.

    The order of operations matters: URLs are removed **before** punctuation
    so the colon/slash characters in URLs do not survive into the clean output.

    Usage::

        cleaner = TextCleaner()
        clean = cleaner.clean("Visit https://example.com!  GDP grew 5.4%.")
        # returns: "visit https example com gdp grew"
    """

    # Pre-compiled regex patterns for speed (applied to every row)
    _URL_PATTERN = re.compile(r"https?://\S+|www\.\S+")
    _PUNCTUATION_PATTERN = re.compile(r"[^a-zA-Z\s]")  # keep only letters + spaces
    _DIGIT_PATTERN = re.compile(r"\d+")
    _WHITESPACE_PATTERN = re.compile(r"\s+")

    def clean(self, text: str) -> str:
        """
        Apply the full cleaning cascade to a single text string.

        Args:
            text: Raw input text (may be None or empty).

        Returns:
            Cleaned, lowercased string with no URLs, punctuation, or digits.
        """
        if not isinstance(text, str) or not text.strip():
            return ""

        # Step 1 — Lowercase
        text = text.lower()

        # Step 2 — Remove URLs (before punctuation so '://' is removed whole)
        text = self._URL_PATTERN.sub("", text)

        # Step 3 — Remove punctuation and symbols (keep only letters and spaces)
        text = self._PUNCTUATION_PATTERN.sub(" ", text)

        # Step 4 — Remove digit characters
        text = self._DIGIT_PATTERN.sub("", text)

        # Step 5 — Collapse multiple spaces and strip
        text = self._WHITESPACE_PATTERN.sub(" ", text).strip()

        return text

    def clean_dataframe(
        self,
        df: pd.DataFrame,
        text_column: str = "text_en",
        target_column: str = "text_clean",
    ) -> pd.DataFrame:
        """
        Add a cleaned-text column to a DataFrame.

        Args:
            df: DataFrame containing the text to clean.
            text_column: Source column (default 'text_en' — the translated text).
            target_column: Name for the new cleaned column.

        Returns:
            DataFrame with ``target_column`` added.
        """
        logger.info("Stage 2 — Text Cleaning")
        result_df = df.copy()
        result_df[target_column] = result_df[text_column].apply(self.clean)

        # Report a few non-empty samples for verification
        non_empty = result_df[target_column].str.len() > 0
        logger.info("  Cleaned %d rows (%d empty after cleaning)", non_empty.sum(), (~non_empty).sum())
        logger.info("  Column '%s' added", target_column)
        return result_df


# ---------------------------------------------------------------------------
# Stage 3 — Tokenization
# ---------------------------------------------------------------------------
class Tokenizer:
    """
    Splits cleaned text into word-level tokens using NLTK's ``word_tokenize``,
    which is backed by the Punkt unsupervised tokenizer.

    Punkt handles:
      - Contractions (e.g. "don't" → ["do", "n't"])
      - End-of-sentence punctuation (already removed by TextCleaner, but
        the tokenizer remains robust if punctuation slips through)

    Usage::

        tokenizer = Tokenizer()
        tokens = tokenizer.tokenize("malaysia gdp grew percent")
        # returns: ["malaysia", "gdp", "grew", "percent"]
    """

    def __init__(self):
        """Ensure the NLTK Punkt tokenizer data is available."""
        try:
            word_tokenize("test")
        except LookupError:
            try:
                # NLTK 3.8.x
                nltk.download("punkt")
                word_tokenize("test")
            except LookupError:
                # NLTK 3.9.x uses punkt_tab
                nltk.download("punkt_tab")

    def tokenize(self, text: str) -> List[str]:
        """
        Tokenize a single cleaned text string into a list of word tokens.

        Args:
            text: Cleaned text (output of TextCleaner).

        Returns:
            List of token strings.  Returns empty list for empty input.
        """
        if not isinstance(text, str) or not text.strip():
            return []
        return word_tokenize(text)

    def tokenize_dataframe(
        self,
        df: pd.DataFrame,
        text_column: str = "text_clean",
        target_column: str = "tokens",
    ) -> pd.DataFrame:
        """
        Add a token-list column to a DataFrame.

        Args:
            df: DataFrame with cleaned text.
            text_column: Source column (default 'text_clean').
            target_column: Name for the new token list column.

        Returns:
            DataFrame with ``target_column`` added (each cell is a list of str).
        """
        logger.info("Stage 3 — Tokenization")
        result_df = df.copy()
        result_df[target_column] = result_df[text_column].apply(self.tokenize)

        token_counts = result_df[target_column].str.len()
        logger.info("  Avg tokens/row: %.1f", token_counts.mean())
        logger.info("  Column '%s' added", target_column)
        return result_df


# ---------------------------------------------------------------------------
# Stage 4 — Stopword Removal
# ---------------------------------------------------------------------------
class StopwordFilter:
    """
    Removes English stopwords (e.g. 'the', 'a', 'is', 'and') from a token list.
    Uses the default NLTK stopword corpus which contains 179 English words.

    Sentiment-bearing words such as 'not', 'no', 'very', 'too', 'above', and
    'below' are intentionally **kept** because they carry affective meaning.
    The filter can be customised by passing a custom stopword set.

    Usage::

        sf = StopwordFilter()
        filtered = sf.filter(["the", "economy", "grew", "very", "fast"])
        # returns: ["economy", "grew", "very", "fast"]
    """

    # Words that carry sentiment or negation — excluded from stop list
    _KEEP = {"not", "no", "nor", "very", "too", "above", "below", "against",
             "won't", "don't", "doesn't", "didn't", "isn't", "aren't",
             "wasn't", "weren't", "haven't", "hasn't", "hadn't", "can't",
             "couldn't", "shouldn't", "mightn't", "mustn't", "needn't",
             "daren't", "shan't", "oughtn't", "wouldn't"}

    def __init__(self, language: str = "english"):
        """
        Args:
            language: Language code for NLTK stopwords (default 'english').
        """
        try:
            self._stop_set = set(stopwords.words(language))
        except LookupError:
            logger.info("Downloading NLTK stopwords corpus...")
            nltk.download("stopwords")
            self._stop_set = set(stopwords.words(language))

        # Remove sentiment-bearing words from the stop set
        self._stop_set -= self._KEEP

    def filter(self, tokens: List[str]) -> List[str]:
        """
        Remove stopwords from a token list.

        Args:
            tokens: List of token strings.

        Returns:
            Filtered list with stopwords removed.
        """
        if not tokens:
            return []
        return [t for t in tokens if t not in self._stop_set]

    def filter_dataframe(
        self,
        df: pd.DataFrame,
        tokens_column: str = "tokens",
        target_column: str = "tokens_no_stop",
    ) -> pd.DataFrame:
        """
        Add a stopword-free token column to a DataFrame.

        Args:
            df: DataFrame with a token list column.
            tokens_column: Source column (default 'tokens').
            target_column: Name for the filtered token column.

        Returns:
            DataFrame with ``target_column`` added.
        """
        logger.info("Stage 4 — Stopword Removal")
        result_df = df.copy()
        result_df[target_column] = result_df[tokens_column].apply(self.filter)

        before = result_df[tokens_column].str.len().sum()
        after = result_df[target_column].str.len().sum()
        logger.info("  Tokens before: %d  →  after: %d  (removed %d)", before, after, before - after)
        logger.info("  Column '%s' added", target_column)
        return result_df


# ---------------------------------------------------------------------------
# Stage 5 — Stemming
# ---------------------------------------------------------------------------
class Stemmer:
    """
    Reduces tokens to their root form using the Porter Stemming Algorithm
    (NLTK's ``PorterStemmer``).

    Stemming is a crude heuristic that chops word endings.  For example:
        "growing"   → "grow"
        "economic"  → "econom"
        "business"  → "busi"

    This is sufficient for bag-of-words sentiment models.  If more accuracy
    is needed (e.g. for transformer-based models), replace with NLTK's
    ``WordNetLemmatizer`` or skip stemming entirely.

    Usage::

        stemmer = Stemmer()
        stems = stemmer.stem(["economy", "grew", "percent"])
        # returns: ["economi", "grew", "percent"]
    """

    def __init__(self):
        """Initialise the Porter Stemmer."""
        self._stemmer = PorterStemmer()

    def stem(self, tokens: List[str]) -> List[str]:
        """
        Apply Porter stemming to each token in the list.

        Args:
            tokens: List of token strings (after stopword removal).

        Returns:
            List of stemmed tokens.
        """
        if not tokens:
            return []
        return [self._stemmer.stem(t) for t in tokens]

    def stem_dataframe(
        self,
        df: pd.DataFrame,
        tokens_column: str = "tokens_no_stop",
        target_column: str = "stemmed_tokens",
    ) -> pd.DataFrame:
        """
        Add a stemmed-token column to a DataFrame.

        Args:
            df: DataFrame with a (filtered) token list column.
            tokens_column: Source column (default 'tokens_no_stop').
            target_column: Name for the stemmed column (default 'stemmed_tokens').

        Returns:
            DataFrame with ``target_column`` added.
        """
        logger.info("Stage 5 — Stemming (Porter)")
        result_df = df.copy()
        result_df[target_column] = result_df[tokens_column].apply(self.stem)
        logger.info("  Column '%s' added", target_column)
        return result_df


# ---------------------------------------------------------------------------
# Pipeline Orchestrator
# ---------------------------------------------------------------------------
class NLPPipeline:
    """
    Orchestrates all five pre-processing stages in sequence.

    Typical usage::

        pipeline = NLPPipeline()
        result = pipeline.run()
        # or with a custom DataFrame:
        # result = pipeline.run(custom_df)

    The pipeline adds these columns:
        text_en           — translated / copied text
        text_clean        — after cleaning
        tokens            — after tokenization
        tokens_no_stop    — after stopword removal
        stemmed_tokens    — after stemming (FINAL)
    """

    def __init__(self):
        self.translator = TranslationPipeline()
        self.cleaner = TextCleaner()
        self.tokenizer = Tokenizer()
        self.stopword_filter = StopwordFilter()
        self.stemmer = Stemmer()

    def run(
        self,
        df: Optional[pd.DataFrame] = None,
        output_path: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Execute the full preprocessing pipeline.

        Args:
            df: Input DataFrame.  If None, loads from ``INPUT_CSV``.
            output_path: Where to save the result.  If None, uses ``OUTPUT_CSV``.
                Pass an empty string to skip saving.

        Returns:
            Fully preprocessed DataFrame with all intermediate columns.
        """
        # --- Load ---
        if df is None:
            logger.info("Loading dataset from %s", INPUT_CSV)
            df = pd.read_csv(INPUT_CSV)
        else:
            df = df.copy()

        logger.info("=" * 55)
        logger.info("STARTING NLP PRE-PROCESSING PIPELINE")
        logger.info("Rows: %d | Columns: %s", len(df), list(df.columns))
        logger.info("=" * 55)

        # --- Stage 1 ---
        df = self.translator.translate_dataframe(df)

        # --- Stage 2 ---
        df = self.cleaner.clean_dataframe(df)

        # --- Stage 3 ---
        df = self.tokenizer.tokenize_dataframe(df)

        # --- Stage 4 ---
        df = self.stopword_filter.filter_dataframe(df)

        # --- Stage 5 ---
        df = self.stemmer.stem_dataframe(df)

        # --- Final summary ---
        logger.info("=" * 55)
        logger.info("PIPELINE COMPLETE")
        logger.info("Columns: %s", list(df.columns))
        logger.info("=" * 55)

        # --- Save ---
        if output_path is None:
            output_path = OUTPUT_CSV
        if output_path:
            os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
            df.to_csv(output_path, index=False)
            logger.info("Saved to %s", output_path)

        return df


# ---------------------------------------------------------------------------
# Standalone execution
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    """
    When run directly (``python preprocessing_pipeline.py``), the pipeline
    reads the input CSV, runs all stages, and writes the preprocessed output.
    """
    # Suppress NLTK download messages after first use
    warnings.filterwarnings("ignore", category=UserWarning, module="nltk")

    pipeline = NLPPipeline()
    result_df = pipeline.run()

    print("\n" + "=" * 55)
    print("PREVIEW — First 3 rows (final stemmed tokens)")
    print("=" * 55)
    for _, row in result_df.head(3).iterrows():
        print(f"  ID={row['id']:>3d} | {row['stemmed_tokens']}")
    print(f"\nTotal rows preprocessed: {len(result_df)}")
