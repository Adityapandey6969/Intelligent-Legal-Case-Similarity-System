# ─────────────────────────────────────────────────────────────
# modules/preprocessor.py  –  Text cleaning & preprocessing
# ─────────────────────────────────────────────────────────────

import re
import nltk
import spacy
from langdetect import detect, LangDetectException

from config.settings import SPACY_MODEL, MAX_INPUT_WORDS, MIN_QUERY_CHARS
from config.legal_stopwords import LEGAL_STOPWORDS

# ── Download NLTK data on first run ────────────────────────────
for _pkg in ["stopwords", "punkt"]:
    try:
        nltk.data.find(f"tokenizers/{_pkg}" if _pkg == "punkt" else f"corpora/{_pkg}")
    except LookupError:
        nltk.download(_pkg, quiet=True)

from nltk.corpus import stopwords as _nltk_sw

_NLTK_STOPWORDS = set(_nltk_sw.words("english"))
_ALL_STOPWORDS  = _NLTK_STOPWORDS | set([w.lower() for w in LEGAL_STOPWORDS])

# ── spaCy model (lazy-loaded) ───────────────────────────────────
_nlp = None

def _get_nlp():
    global _nlp
    if _nlp is None:
        try:
            _nlp = spacy.load(SPACY_MODEL)
        except OSError:
            raise RuntimeError(
                f"spaCy model '{SPACY_MODEL}' not found.\n"
                "Run:  python -m spacy download en_core_web_sm"
            )
    return _nlp


# ═══════════════════════════════════════════════════════════════
# 1. RAW CLEANING  (fast, regex-only)
# ═══════════════════════════════════════════════════════════════

def clean_text(text: str) -> str:
    """
    Apply fast regex-based cleaning to raw legal case text.

    Steps
    -----
    1. Lowercase
    2. Remove legal citation patterns  (2019 AIR 45, [2020] SCC 12, etc.)
    3. Remove dates
    4. Remove special characters and digits (keep letters + spaces)
    5. Collapse whitespace
    """
    if not isinstance(text, str):
        return ""

    text = text.lower().strip()

    # Legal citation noise  e.g. "1999 AIR 123" or "(2021) 3 SCC 400"
    text = re.sub(r"\(?\d{4}\)?\s*(?:AIR|SCC|SCR|HC|SC|ILR|MLJ)\s*\d+", " ", text)

    # Date patterns
    text = re.sub(r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b", " ", text)
    text = re.sub(r"\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)\w*\s+\d{1,2},?\s+\d{4}\b",
                  " ", text, flags=re.IGNORECASE)

    # Remove remaining numbers and special chars — keep only alpha + space
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    return text


# ═══════════════════════════════════════════════════════════════
# 2. FULL PREPROCESSING  (with spaCy lemmatization)
# ═══════════════════════════════════════════════════════════════

def preprocess(text: str, max_words: int = MAX_INPUT_WORDS) -> str:
    """
    Full preprocessing pipeline:
    clean → tokenize → remove stopwords → lemmatize → filter short tokens.

    Returns a clean string of space-joined lemmas ready for TF-IDF / SBERT.
    """
    text = clean_text(text)

    # Truncate very long texts
    words = text.split()
    if len(words) > max_words:
        text = " ".join(words[:max_words])

    nlp = _get_nlp()

    # Disable unused components for speed
    with nlp.select_pipes(enable=["tok2vec", "tagger", "lemmatizer"]):
        doc = nlp(text)

    tokens = [
        token.lemma_
        for token in doc
        if token.is_alpha              # alphabetic only
        and len(token.text) > 2        # no single/double-char tokens
        and token.lemma_ not in _ALL_STOPWORDS
    ]

    return " ".join(tokens)


# ═══════════════════════════════════════════════════════════════
# 3. INPUT VALIDATION
# ═══════════════════════════════════════════════════════════════

class ValidationError(Exception):
    pass


def validate_input(text: str) -> str:
    """
    Validate and return the raw text if valid, raise ValidationError otherwise.
    """
    if not text or not text.strip():
        raise ValidationError("Input is empty. Please enter some legal case text.")

    if len(text.strip()) < MIN_QUERY_CHARS:
        raise ValidationError(
            f"Input is too short ({len(text.strip())} characters). "
            f"Please provide at least {MIN_QUERY_CHARS} characters."
        )

    # Language check (English only)
    try:
        lang = detect(text[:2000])
        if lang != "en":
            raise ValidationError(
                f"Input appears to be in language '{lang}'. "
                "Currently only English legal texts are supported."
            )
    except LangDetectException:
        pass  # If detection fails, let it through

    # Check the text is not all noise after cleaning
    cleaned = preprocess(text)
    tokens = cleaned.split()
    if len(tokens) < 10:
        raise ValidationError(
            "Input doesn't contain enough meaningful legal text after processing. "
            "Please provide a more detailed case description."
        )

    return text.strip()


# ═══════════════════════════════════════════════════════════════
# 4. BATCH PREPROCESSING
# ═══════════════════════════════════════════════════════════════

def preprocess_corpus(texts: list[str], show_progress: bool = True) -> list[str]:
    """
    Preprocess a list of case texts.
    Returns a list of clean preprocessed strings.
    """
    from tqdm import tqdm
    iterator = tqdm(texts, desc="Preprocessing corpus") if show_progress else texts
    return [preprocess(t) for t in iterator]
