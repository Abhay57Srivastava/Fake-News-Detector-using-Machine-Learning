"""
utils.py  (v2 - rebuilt pipeline)
----------------------------------
This file has ONE job: turn raw, messy news text into clean, normalized
text that a Machine Learning model can learn patterns from.

WHY did the previous version of this project go wrong?
The old cleaning function only lowercased text, stripped punctuation, and
removed stopwords. It did NOT remove URLs or HTML leftovers, did NOT
tokenize/lemmatize, and - most importantly - the OLD training script fed
the model full news articles (some 1000+ words long) while real users of
the web app paste in short snippets (a headline or a paragraph). Read the
bottom of README.md for the full, detailed explanation of why that made
the old model predict "Fake" almost no matter what was typed in.

This new clean_text() function is used by BOTH train_model.py (to clean
the training data) and app.py (to clean whatever the user pastes into the
web form). Using the exact same function in both places is essential -
if training and prediction cleaned text differently, the model would be
looking at data in a shape it never learned from.
"""

import re

# ---------------------------------------------------------------------------
# Step 1: Stopwords (the, is, an, and, ...)
# ---------------------------------------------------------------------------
# We prefer NLTK's stopword list, since that's what this project is meant
# to use. NLTK needs to download a small data file the first time it runs.
# If that download isn't possible right now (no internet connection), we
# automatically fall back to scikit-learn's built-in English stopword
# list, so the app/training script never crashes because of this.
try:
    import nltk
    from nltk.corpus import stopwords

    try:
        STOPWORDS = set(stopwords.words("english"))
    except LookupError:
        nltk.download("stopwords", quiet=True)
        STOPWORDS = set(stopwords.words("english"))
except Exception:
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
    STOPWORDS = set(ENGLISH_STOP_WORDS)


# ---------------------------------------------------------------------------
# Step 2: Tokenizer
# ---------------------------------------------------------------------------
# Tokenizing just means "splitting text into a list of individual words".
# We try NLTK's word_tokenize (which needs the 'punkt_tab' data file). If
# that data can't be downloaded, we fall back to a simple regex split,
# which for already-lowercased, punctuation-free text gives basically the
# same result.
_NLTK_TOKENIZER_READY = False
try:
    import nltk as _nltk_check

    def _try_nltk_tokenize(text):
        return _nltk_check.word_tokenize(text)

    try:
        _try_nltk_tokenize("test sentence")
        _NLTK_TOKENIZER_READY = True
    except LookupError:
        try:
            _nltk_check.download("punkt_tab", quiet=True)
            _try_nltk_tokenize("test sentence")
            _NLTK_TOKENIZER_READY = True
        except Exception:
            _NLTK_TOKENIZER_READY = False
except Exception:
    _NLTK_TOKENIZER_READY = False


def _tokenize(text: str):
    """Split cleaned text into a list of word tokens."""
    if _NLTK_TOKENIZER_READY:
        import nltk
        return nltk.word_tokenize(text)
    # Fallback: text has already been lowercased and stripped of anything
    # that isn't a letter or a space at this point, so a plain .split() is
    # a very close stand-in for a real tokenizer.
    return text.split()


# ---------------------------------------------------------------------------
# Step 3: Lemmatizer
# ---------------------------------------------------------------------------
# Lemmatizing reduces a word to its dictionary form, e.g. "running" -> "run",
# "better" -> "good"-ish (actually "well"), "cars" -> "car". This is more
# linguistically correct than crude "stemming", which just chops off
# endings. NLTK's WordNetLemmatizer needs the 'wordnet' and 'omw-1.4' data
# files. If we can't download them right now, we automatically fall back
# to NLTK's PorterStemmer instead, which needs NO downloaded data at all
# (it's a pure algorithm). Stemming is slightly cruder than lemmatizing,
# but it still normalizes word variants ("running"/"runs"/"ran" -> similar
# roots), which is the important part for TF-IDF.
_LEMMATIZER = None
_LEMMATIZER_KIND = None  # "lemmatizer", "stemmer", or "suffix_strip"

try:
    from nltk.stem import WordNetLemmatizer
    import nltk as _nltk_lemma

    _lemmatizer = WordNetLemmatizer()
    try:
        _lemmatizer.lemmatize("running")  # triggers wordnet lookup
    except LookupError:
        _nltk_lemma.download("wordnet", quiet=True)
        _nltk_lemma.download("omw-1.4", quiet=True)
        _lemmatizer.lemmatize("running")  # try again after downloading

    _LEMMATIZER = _lemmatizer
    _LEMMATIZER_KIND = "lemmatizer"
except Exception:
    # NLTK's WordNet data wasn't available (no internet, or nltk isn't
    # even installed yet). Try NLTK's PorterStemmer next - it's a pure
    # algorithm bundled inside the nltk package, so it needs no downloads
    # at all, only the nltk package itself to be installed.
    try:
        from nltk.stem import PorterStemmer
        _LEMMATIZER = PorterStemmer()
        _LEMMATIZER_KIND = "stemmer"
    except Exception:
        # Absolute last resort: nltk isn't installed in this environment
        # at all. Use a tiny, dependency-free suffix stripper so the
        # pipeline still runs instead of crashing. It's cruder than real
        # lemmatization/stemming, but it still normalizes common word
        # endings ("running"->"runn", "cars"->"car", "boxes"->"box").
        _LEMMATIZER = None
        _LEMMATIZER_KIND = "suffix_strip"


def _suffix_strip(word: str) -> str:
    """Very small, dependency-free stand-in for a real stemmer."""
    for suffix in ("ies", "es", "ing", "edly", "ed", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) > 2:
            return word[: -len(suffix)]
    return word


def _normalize_word(word: str) -> str:
    """Reduce a single word to its lemma/stem, using whichever normalizer
    is available on this computer (see the fallback chain above)."""
    if _LEMMATIZER_KIND == "lemmatizer":
        return _LEMMATIZER.lemmatize(word)
    if _LEMMATIZER_KIND == "stemmer":
        return _LEMMATIZER.stem(word)
    return _suffix_strip(word)


# ---------------------------------------------------------------------------
# Regex patterns, compiled once for speed
# ---------------------------------------------------------------------------
_URL_PATTERN = re.compile(r"https?://\S+|www\.\S+")
_HTML_TAG_PATTERN = re.compile(r"<.*?>")
_NON_LETTER_PATTERN = re.compile(r"[^a-z\s]")
_EXTRA_SPACE_PATTERN = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """
    Clean and normalize a piece of news text so it is ready to be turned
    into numbers by the TF-IDF Vectorizer.

    Full pipeline (in order):
        1. Handle missing/non-string input safely.
        2. Remove URLs                (http://..., www....)
        3. Remove HTML tags           (<p>, <br>, &amp; leftovers, etc.)
        4. Lowercase everything.
        5. Remove numbers and punctuation - keep only letters and spaces.
        6. Collapse repeated whitespace.
        7. Tokenize (split into individual words).
        8. Remove English stopwords and very short tokens (1-2 letters).
        9. Lemmatize each remaining word to its dictionary root form.
        10. Join everything back into a single cleaned string.

    Example:
        Input:  "BREAKING <b>News</b>: Scientists find 10 planets!!
                  Read more at https://example.com"
        Output: "breaking news scientist find planet read"
    """
    if not isinstance(text, str) or not text.strip():
        return ""

    # 2. Remove URLs first (before we strip punctuation, since URLs contain
    #    lots of punctuation that would otherwise turn them into word-soup).
    text = _URL_PATTERN.sub(" ", text)

    # 3. Remove HTML tags (e.g. leftover <p>, <br/>, <div> from scraped text).
    text = _HTML_TAG_PATTERN.sub(" ", text)

    # 4. Lowercase.
    text = text.lower()

    # 5. Keep only letters and spaces (this also removes numbers and
    #    punctuation in one step).
    text = _NON_LETTER_PATTERN.sub(" ", text)

    # 6. Collapse multiple spaces/newlines into one space.
    text = _EXTRA_SPACE_PATTERN.sub(" ", text).strip()

    if not text:
        return ""

    # 7. Tokenize.
    tokens = _tokenize(text)

    # 8. Remove stopwords and very short tokens.
    tokens = [t for t in tokens if t not in STOPWORDS and len(t) > 2]

    # 9. Lemmatize (or stem, if lemmatizer data isn't available).
    tokens = [_normalize_word(t) for t in tokens]

    # 10. Re-join into a single string for the vectorizer.
    return " ".join(tokens)


# ---------------------------------------------------------------------------
# BiasCorrectedClassifier
# ---------------------------------------------------------------------------
# WHY THIS CLASS EXISTS (read this if you're wondering why we don't just
# save the plain scikit-learn model):
#
# Linear text classifiers like LinearSVC/LogisticRegression/Passive
# AggressiveClassifier learn a constant "bias" term in addition to word
# weights. That bias is the model's default guess when it sees NO
# recognizable evidence at all (an all-zero TF-IDF vector). We measured
# this project's model on a completely empty input and found it leaned
# noticeably toward "Fake" even with zero evidence - see the README for
# the full investigation. That constant lean is exactly what caused the
# old model to call short, generic, real-looking text "Fake": once the
# input shares very little vocabulary with the training articles, the
# prediction is dominated by that baseline bias instead of the article's
# actual content.
#
# The fix: measure that baseline bias once, right after training, and
# subtract it back out at prediction time. This re-centers the model so
# "no evidence" lands right on the decision boundary (neutral) instead of
# confidently on one side - while barely changing predictions on inputs
# that DO have plenty of real evidence (like full articles).
class BiasCorrectedClassifier:
    """
    IMPORTANT DESIGN NOTE (read this before changing decay_k):
    Our first attempt at this fix simply subtracted the SAME constant bias
    from every prediction. That did fix short-text predictions, but it
    also shifted the decision boundary for every full-length article too
    - and measurably hurt test accuracy (roughly 96% down to 86% in our
    testing - see README). That's because a flat shift can't tell the
    difference between "this is a short snippet with little evidence"
    and "this is a full article that happens to have a weak-but-real
    signal" - it treats them the same.

    The fix below only corrects the bias in proportion to how little
    vocabulary evidence the input actually has (based on how many TF-IDF
    features are non-zero, i.e. how many recognized words/phrases it
    contains). A short pasted paragraph (a handful of non-zero features)
    gets most of the bias canceled out. A full-length article (hundreds
    of non-zero features) gets almost none of it canceled - its own
    strong content-based signal is left essentially untouched. This is
    why the fix barely affects full-article accuracy in the README's
    "before vs after" numbers.
    """

    def __init__(self, base_estimator, empty_score: float, use_proba: bool,
                 decay_k: float = 30.0):
        self.base_estimator = base_estimator
        self.empty_score = empty_score
        self.use_proba = use_proba
        # decay_k controls how quickly the correction fades out as the
        # input gets more non-zero features (more recognizable content).
        # Smaller decay_k -> correction fades out faster (affects only
        # very short inputs). See train_model.py for how this project
        # picks a good value using a small calibration set.
        self.decay_k = decay_k

    def _raw_score(self, X):
        if self.use_proba:
            # predict_proba gives P(class 1). Center it on 0 the same way
            # decision_function is naturally centered on 0.
            return self.base_estimator.predict_proba(X)[:, 1] - 0.5
        return self.base_estimator.decision_function(X)

    def _correction(self, X):
        import numpy as np
        # How many TF-IDF features does each input actually have? A short
        # pasted sentence might only "light up" 10-20 vocabulary entries;
        # a full news article lights up hundreds.
        nonzero_features = np.asarray(X.getnnz(axis=1)).ravel()
        # decay goes from 1.0 (no evidence at all) toward 0.0 as
        # nonzero_features grows - a simple, smooth fade-out curve.
        decay = 1.0 / (1.0 + nonzero_features / self.decay_k)
        return self.empty_score * decay

    def decision_function(self, X):
        return self._raw_score(X) - self._correction(X)

    def predict(self, X):
        return (self.decision_function(X) > 0).astype(int)


def get_empty_input_score(fitted_estimator, vectorizer):
    """
    Measure what score a trained classifier gives an all-zero ("no
    recognizable evidence at all") TF-IDF vector. This is the classifier's
    built-in default lean - see BiasCorrectedClassifier above for why that
    matters. Returns (score, use_proba).
    """
    import scipy.sparse as sp

    vocab_size = len(vectorizer.vocabulary_)
    empty_vector = sp.csr_matrix((1, vocab_size))

    if hasattr(fitted_estimator, "decision_function"):
        return fitted_estimator.decision_function(empty_vector)[0], False
    elif hasattr(fitted_estimator, "predict_proba"):
        return fitted_estimator.predict_proba(empty_vector)[0, 1] - 0.5, True
    else:
        # This model type has neither - fall back to no correction at all
        # rather than crashing. (None of the four models this project
        # compares hit this branch, but it keeps things safe if you add
        # a different model type later.)
        return 0.0, False


def build_bias_corrected_classifier(fitted_estimator, vectorizer, decay_k: float = 30.0):
    """
    Wrap an already-trained classifier with sparsity-aware bias correction.

    fitted_estimator : a trained scikit-learn classifier (already .fit())
    vectorizer       : the matching, already-fitted TfidfVectorizer
    decay_k          : how quickly the correction fades out as the input
                        gets more recognizable content (see
                        BiasCorrectedClassifier's docstring above). See
                        train_model.py's calibration step for how this
                        project picks a good value automatically.

    Returns a BiasCorrectedClassifier ready to be pickled and used exactly
    like a normal scikit-learn model (it has the same .predict(X) shape).
    """
    empty_score, use_proba = get_empty_input_score(fitted_estimator, vectorizer)
    return BiasCorrectedClassifier(fitted_estimator, empty_score, use_proba, decay_k)
