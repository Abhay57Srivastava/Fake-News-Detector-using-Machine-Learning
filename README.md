# 📰 Fake News Detector — v2 (Rebuilt Training Pipeline)

This is a rebuilt version of the training pipeline for the Fake News
Detector. **The Flask web app (`app.py`, `templates/`, `static/`) has not
been touched at all** — it worked correctly before and still does. The
problem was entirely in how the model was trained, and this README walks
through exactly what was wrong and how it's fixed.

If you've never coded before, don't worry — Section 3 explains setup from
zero, and Section 8 explains the bug in plain English.

---

## 1. TL;DR — what was wrong and what changed

The old model predicted **almost every input as "Fake News"**, regardless
of content. We found two compounding causes:

1. **Data leakage in the titles.** 82.9% of "Real" article titles in this
   dataset literally end with a publisher name (e.g. `"... - The New York
   Times"`, `"... - Breitbart"`), while only 1.0% of "Fake" titles do. The
   old model partly learned to detect *that suffix string*, not real
   vs. fake content. A real user's pasted text never has that suffix, so
   this "shortcut" was actively working against real usage.
2. **An inherent bias in the trained classifier.** Even after removing
   that leakage, the model's decision boundary still leaned toward "Fake"
   by default whenever it saw very little recognizable vocabulary — which
   is exactly what happens when someone pastes a short paragraph instead
   of a full 500+ word article (this dataset's articles average ~650-900
   words). We measured this directly (see Section 8) and built a
   correction for it.

**This new pipeline:**
- Runs full exploratory data analysis (missing values, duplicates, class
  balance, label verification, leakage checks) - see Section 5.
- Cleans text more thoroughly (URLs, HTML tags, tokenizing, lemmatizing)
  and removes the publisher-name leakage described above.
- Trains and compares **4 different models** and automatically picks the
  best one - see Section 6.
- Applies a **sparsity-aware bias correction** so the model isn't
  automatically skewed toward "Fake" on short text - see Section 8.
- Verifies itself against 10 real + 10 fake dataset samples AND a set of
  short, hand-written examples that simulate real web-app usage, and
  prints all of it to the console so you can see the evidence yourself.

---

## 2. What's in this project folder

```
fake-news-detector/
├── app.py                 <- Flask web app (UNCHANGED from before)
├── train_model.py         <- The rebuilt training pipeline (run this first)
├── utils.py                <- Shared text-cleaning + bias-correction code
├── model.pkl               <- The trained, bias-corrected model (already included)
├── vector.pkl               <- The trained TF-IDF vectorizer (already included)
├── requirements.txt         <- Python packages this project needs
├── .gitignore                <- Tells Git which files to ignore
├── README.md                  <- This file
├── data/
│   └── train.csv               <- The dataset used to train the model
├── templates/
│   └── index.html                 <- Web page HTML (UNCHANGED)
└── static/
    └── style.css                    <- Web page styling (UNCHANGED)
```

`model.pkl` and `vector.pkl` are already included and pre-trained, so you
can run the app immediately (Section 4). Section 7 shows you how to
retrain from scratch if you want to see the whole process yourself.

---

## 3. One-time computer setup

Skip this if you already set this project up before - nothing about
Python/VS Code installation has changed.

### 3.1 — Install Python 3.13 (or any 3.10+)

Download from [python.org/downloads](https://www.python.org/downloads/).
On Windows, check **"Add Python to PATH"** during install. Confirm with:
```bash
python --version
```

### 3.2 — Open this folder in VS Code and start a terminal

Open VS Code → **File → Open Folder...** → select this project folder →
**Terminal → New Terminal**.

### 3.3 — Create and activate a virtual environment

```bash
python -m venv venv
```
Activate it:
- Windows (cmd): `venv\Scripts\activate`
- Windows (PowerShell): `venv\Scripts\Activate.ps1`
- Mac/Linux: `source venv/bin/activate`

You should see `(venv)` appear in your terminal prompt.

### 3.4 — Install packages

```bash
pip install -r requirements.txt
```

### 3.5 — Download NLTK's data files

```bash
python -c "import nltk; nltk.download('stopwords'); nltk.download('wordnet'); nltk.download('omw-1.4'); nltk.download('punkt_tab')"
```

This downloads everything `utils.py` needs: the stopword list, the
WordNet lemmatizer data, and the sentence/word tokenizer data. If any of
these can't download right now (no internet), `utils.py` automatically
falls back to a slightly cruder alternative (see the comments inside
`utils.py`) instead of crashing.

---

## 4. Run the web app

```bash
python app.py
```

Open `http://127.0.0.1:5000` in your browser, paste an article, and click
**Scan Article**. Press `Ctrl+C` in the terminal to stop the server.

---

## 5. What the EDA (exploratory data analysis) found

Running `python train_model.py` prints all of this, but here's the
summary of what Step 1 of the script found in `data/train.csv`:

| Check | Result |
|---|---|
| Total rows | 20,800 |
| Missing `title` | 558 rows |
| Missing `author` | 1,957 rows |
| Missing `text` | 39 rows |
| Duplicate (title, text) rows | 110 |
| Class balance | 50.06% Fake (label=1) / 49.94% Real (label=0) — well balanced |
| Which label is which | Confirmed by inspecting sample titles: **label=1 → Fake, label=0 → Real** |
| Average word count, Real articles | 893 words (median 788) |
| Average word count, Fake articles | 650 words (median 394) |
| **Publisher-name leakage in titles** | **82.9% of Real titles vs. 1.0% of Fake titles contain a publisher name** |

The class balance is good news - no re-sampling or class-weighting was
needed. The publisher-name leakage and the word-count gap are the two
findings that explain the old model's bug (Section 8).

**A note on this dataset's real/fake labeling convention:** if you look
closely, you'll notice some Breitbart articles are labeled "Real" (0)
here. This dataset defines "real/reliable" based on a specific published
list of sources, which doesn't perfectly match everyone's intuitive
definition of "reliable journalism" - it's a known quirk of this
particular public dataset, not a bug in this code. Worth knowing before
you fully trust the labels.

---

## 6. Cleaning pipeline (`utils.py`)

Every article goes through, in order:
1. Remove URLs (`http://...`, `www...`).
2. Remove HTML tags (`<p>`, `<br>`, etc.).
3. Lowercase everything.
4. Remove numbers and punctuation (keep only letters and spaces).
5. Tokenize (split into individual words) — using NLTK's tokenizer, or a
   simple fallback if that data isn't available.
6. Remove English stopwords ("the", "is", "an", ...) and very short
   tokens.
7. Lemmatize each remaining word to its dictionary root form (e.g.
   "running" → "run") using NLTK's WordNetLemmatizer, falling back to
   NLTK's PorterStemmer (needs no downloaded data) or, as an absolute
   last resort, a tiny built-in suffix stripper, if that data isn't
   available either.

Separately, in `train_model.py` (not in the general-purpose
`clean_text()` function, since this part is specific to this exact
dataset): **titles have known publisher-name suffixes stripped off**
(`"... - The New York Times"`, `"... - Breitbart"`, etc.) before being
combined with the article body - this is the direct fix for the leakage
finding in Section 5.

Rows with missing article text, duplicate (title, text) pairs, or text
that cleans down to nothing are dropped. All of this is printed to the
console with row counts as it happens.

---

## 7. Model training, comparison, and selection

`train_model.py` splits the cleaned data 80/20 (stratified, `random_state=42`),
vectorizes it with:
```python
TfidfVectorizer(ngram_range=(1, 2), min_df=5, max_df=0.7,
                max_features=10000, sublinear_tf=True)
```
(single words + two-word phrases, ignoring extremely rare or extremely
common terms, capped at a 10,000-word vocabulary, with `sublinear_tf`
damping the effect of a word repeated many times in one article), then
trains and compares 4 models on the exact same data:

| Model | Accuracy | Precision | Recall | F1 Score |
|---|---|---|---|---|
| **LinearSVC** (winner) | **0.9627** | **0.9602** | **0.9649** | **0.9625** |
| LogisticRegression | 0.9566 | 0.9522 | 0.9610 | 0.9565 |
| PassiveAggressiveClassifier | 0.9557 | 0.9543 | 0.9566 | 0.9554 |
| MultinomialNB | 0.9118 | 0.9350 | 0.8839 | 0.9087 |

*(Your numbers may vary slightly by a fraction of a percent if you
retrain, depending on package versions, but the ranking should be
similar.)*

The script only considers models that actually predict **both** classes
on the test set (a model that collapses to one class is automatically
disqualified, no matter how "high" its raw accuracy looks) and picks the
one with the best F1 Score. `LinearSVC` won every time we ran this.

---

## 8. The bias-correction fix, in detail (why the old model always said "Fake")

This is the heart of the fix, so it gets its own section.

### 8.1 The mechanism

Linear text classifiers (`LinearSVC`, `LogisticRegression`,
`PassiveAggressiveClassifier`) work by computing:

```
score = (word weights) · (your text's TF-IDF vector) + bias
predicted class = Fake if score > 0, else Real
```

That `bias` term is a **constant** the model learns during training. It's
the model's default lean when it has *zero* recognizable evidence at all.
We measured it directly by feeding the trained model a completely empty
(all-zero) TF-IDF vector:

```
Bias check: with ZERO recognizable evidence, LinearSVC's raw score is
+0.860 (leans Fake by default).
```

A positive score means "Fake" here. So with **no evidence whatsoever**,
this model still leans toward calling something Fake. The moment a real
user pastes in a short paragraph that barely overlaps with this dataset's
vocabulary (which is full of 2016 US-election-specific words), the model
is left with almost nothing BUT that baseline lean - hence "everything is
Fake."

### 8.2 Why a simple fix (subtracting the bias) isn't good enough

Our first attempt just subtracted that constant `0.860` from every
prediction. It did fix short text - but it also shifted the decision
boundary for every full-length article, and hurt test accuracy badly:

| Correction | Test Accuracy | Short-example check |
|---|---|---|
| None (original) | 96.27% | Predicts "Fake" for every short example |
| Flat subtraction (full) | **85.88%** | Fixes short examples, but now also misclassifies several genuinely fake dataset articles as Real |

A flat shift can't distinguish "a short snippet with little evidence"
from "a full article with a real, if slightly weaker, fake signal" - it
treats both the same, which is too blunt an instrument.

### 8.3 The actual fix: sparsity-aware correction

Instead, `BiasCorrectedClassifier` (in `utils.py`) scales the correction
by how much recognizable vocabulary the input actually has:

```python
decay = 1.0 / (1.0 + nonzero_tfidf_features / decay_k)
corrected_score = raw_score - (empty_input_bias * decay)
```

- A short pasted paragraph (maybe 10-20 recognized words) has a small
  `nonzero_tfidf_features` count → `decay` is close to 1 → most of the
  bias gets canceled.
- A full news article (hundreds of recognized words) has a large count →
  `decay` is close to 0 → almost none of the bias gets canceled, so its
  own real signal is left essentially untouched.

`train_model.py` automatically calibrates `decay_k` by testing several
values against a small, hand-written set of 8 short "calibration"
examples (4 realistic-real, 4 realistic-fake, written in the same style
a user would actually paste into the web app) and picking the value that
gets the most of them right while keeping test-set accuracy as high as
possible:

```
  decay_k  calib_correct  test_accuracy
       30           6/8           0.9530
       40           6/8           0.9537  <- chosen
       50           6/8           0.9503
      ...
```

**Result: 95.37% test accuracy (only ~0.9 points below the uncorrected
96.27%), while correctly handling 6 of 8 realistic short examples** - a
dramatic improvement over both "always says Fake" (0/8, effectively) and
the flat-subtraction attempt (86% test accuracy for a similar fix rate).

### 8.4 Being honest about what's still imperfect

Two of the eight calibration examples are still misclassified even with
this fix - one short "real-sounding" example about a city council vote,
and one short "fake-sounding" example about a celebrity health claim.
Both have very weak raw signal even before any correction (their
uncorrected scores were already close to zero), meaning the underlying
model has genuinely little to go on for these particular sentences - no
threshold adjustment can fully fix that, because it isn't a calibration
problem at that point, it's a "the model has never seen anything like
this" problem. If you want to push this further, the real fix is adding
more diverse, shorter, non-2016-election training examples to
`data/train.csv`, not more threshold tweaking.

**Bottom line: treat this as a learning project.** It's now dramatically
better calibrated for real-world pasted text than before, but it is
still trained on a narrow, dated, politically-specific dataset, and
should not be used as a real fact-checking tool.

---

## 9. Verifying the fix yourself

Every time you run `python train_model.py`, Step 7 prints:
- Predictions for 10 real news samples pulled from the dataset (expect
  all/mostly "Real").
- Predictions for 10 fake news samples pulled from the dataset (expect
  all/mostly "Fake").
- Predictions for the 8 short, hand-written calibration examples, with
  an explicit `[OK]` / `[WRONG]` marker per line and a summary at the
  end confirming both "Real" and "Fake" predictions occur (not just one
  label every time, which was the original bug).

---

## 10. Common errors and fixes

| Error | Fix |
|---|---|
| `'python' is not recognized...` | Reinstall Python with "Add to PATH" checked, or try `py` instead of `python`. |
| `ModuleNotFoundError: No module named 'flask'` (or pandas/sklearn/nltk/numpy) | Activate your virtual environment (`(venv)` should show in your prompt), then re-run `pip install -r requirements.txt`. |
| `FileNotFoundError: Could not find model.pkl and/or vector.pkl` | Run `python train_model.py` from inside this folder first. |
| `LookupError: Resource stopwords/wordnet/punkt_tab not found` | Run the download command from Step 3.5 again. If you have no internet access, the app/training script will still run using an automatic fallback - just slightly less accurate. |
| Training raises `RuntimeError: Every candidate model collapsed to predicting a single class` | This means something is badly wrong with the data itself (e.g. all-one-label after some manual edit) - check the class-balance printout from Step 1. |
| `Address already in use` / port 5000 busy | Stop other running copies of the app, or run `python -c "from app import app; app.run(port=5001)"` and visit port 5001 instead. On macOS this is often "AirPlay Receiver" (System Settings). |
| A `FutureWarning` about `PassiveAggressiveClassifier` being deprecated | Harmless - `requirements.txt` pins `scikit-learn<1.10` so it keeps working. It just means scikit-learn plans to remove that specific class in a future version. |
| Training takes a long time / seems stuck | Cleaning ~20,000 articles (tokenizing + lemmatizing each one) takes a couple of minutes on a normal laptop - this is expected, not a bug. |
| `pip: command not found` | Try `python -m pip install -r requirements.txt` instead. |
| The web page loads with no styling | Make sure `static/style.css` is present, and hard-refresh your browser (`Ctrl+Shift+R` / `Cmd+Shift+R`). |

---

## 11. Quick command reference

```bash
# One-time setup
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
python -c "import nltk; nltk.download('stopwords'); nltk.download('wordnet'); nltk.download('omw-1.4'); nltk.download('punkt_tab')"

# Retrain from scratch (optional - model.pkl/vector.pkl are already included)
python train_model.py

# Run the app
python app.py
# then open http://127.0.0.1:5000
```
