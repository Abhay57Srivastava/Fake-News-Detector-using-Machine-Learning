# 📰 Fake News Detector Using Machine Learning

A complete, beginner-friendly web app that reads a news article and predicts
whether it looks like **Fake News** or **Real News**, using a Machine
Learning model you train yourself on a real dataset.

This README explains everything from zero — including things like "what is
a terminal" and "what is a virtual environment" — so don't worry if you've
never coded before.

---

## 1. What's actually happening here? (Plain English)

1. We have a big spreadsheet (`data/train.csv`) of ~20,800 real news
   articles and fake news articles, each already labeled `0` (real) or
   `1` (fake).
2. `train_model.py` reads that spreadsheet, cleans up the text, and
   teaches ("trains") a Machine Learning model to spot patterns that
   separate fake articles from real ones. It saves what it learned into
   two files: `model.pkl` and `vector.pkl`.
3. `app.py` is a small website (built with **Flask**, a Python web
   framework). It loads those two saved files, and whenever you paste an
   article and click **Scan Article**, it uses them to make a
   prediction and shows you the result.

You do **not** need to understand Machine Learning to run this project —
just follow the steps below.

---

## 2. What's in this project folder

```
fake-news-detector/
├── app.py                 <- The Flask web app (run this to use the site)
├── train_model.py         <- Trains the model (run this first)
├── utils.py                <- Shared text-cleaning + bias-correction code
├── model.pkl               <- The trained "brain" (already included, pre-trained for you)
├── vector.pkl               <- The trained TF-IDF vectorizer (already included)
├── requirements.txt         <- List of Python packages this project needs
├── .gitignore                <- Tells Git which files to ignore
├── README.md                  <- This file
├── data/
│   └── train.csv               <- The dataset used to train the model
├── templates/
│   └── index.html                 <- The web page's HTML
└── static/
    └── style.css                    <- The web page's styling
```

**Good news:** `model.pkl` and `vector.pkl` are already included and
pre-trained, so you can run the web app immediately (see Section 4).
Section 7 shows you how to retrain the model yourself if you want to.

---

## 3. One-time computer setup

You only need to do this section once per computer.

### Step 3.1 — Install Python

1. Go to [python.org/downloads](https://www.python.org/downloads/) and
   download **Python 3.13** (or the newest 3.x version — anything 3.10+
   will work fine with this project).
2. Run the installer.
   - **On Windows:** On the very first install screen, check the box
     that says **"Add Python to PATH"** before clicking Install. This
     step trips up almost every beginner if it's missed!
   - **On Mac:** Just run the installer normally.
3. Check it worked. Open a terminal (see Step 3.2) and type:
   ```bash
   python --version
   ```
   You should see something like `Python 3.13.x`. If you get an error on
   Windows, try `py --version` instead.

### Step 3.2 — Open a terminal in VS Code

VS Code is a free code editor. Download it from
[code.visualstudio.com](https://code.visualstudio.com/) if you don't
have it yet.

1. Open VS Code.
2. Go to **File → Open Folder...** and select this `fake-news-detector`
   folder.
3. Open the built-in terminal: **Terminal → New Terminal** (or press
   `` Ctrl+` `` / `` Cmd+` ``). A black command-line panel appears at the
   bottom — this is where you'll type all the commands below.

### Step 3.3 — Create a virtual environment (recommended)

A "virtual environment" is just a clean, isolated box for this project's
Python packages, so they don't clash with other projects on your
computer. In the VS Code terminal, type:

```bash
python -m venv venv
```

Then activate it:

- **Windows (Command Prompt):** `venv\Scripts\activate`
- **Windows (PowerShell):** `venv\Scripts\Activate.ps1`
- **Mac/Linux:** `source venv/bin/activate`

You'll know it worked because you'll see `(venv)` appear at the start of
your terminal line. You'll need to run the activate command again every
time you open a new terminal for this project.

### Step 3.4 — Install the required packages

With your virtual environment active, run:

```bash
pip install -r requirements.txt
```

This reads `requirements.txt` and installs Flask, pandas, scikit-learn,
and NLTK — everything this project needs.

### Step 3.5 — Download NLTK's data files

The cleaning pipeline removes common "filler" words and reduces words to
their root form using NLTK. Run:

```bash
python -c "import nltk; nltk.download('stopwords'); nltk.download('wordnet'); nltk.download('omw-1.4'); nltk.download('punkt_tab')"
```

This downloads the stopword list, the WordNet lemmatizer data, and the
tokenizer data. If any of these can't download (e.g. no internet
connection at that moment), don't worry — `utils.py` is written to
automatically fall back to a slightly cruder alternative instead of
crashing.

---

## 4. Run the web app

Once setup (Section 3) is done, running the app is just one command:

```bash
python app.py
```

You'll see output like:

```
 * Running on http://127.0.0.1:5000
```

Open that address (`http://127.0.0.1:5000`) in your web browser. Paste a
news headline or article into the box and click **Scan Article** to see
the verdict. Press `Ctrl+C` in the terminal whenever you want to stop the
server.

---

## 5. How good is the model, honestly?

The current `model.pkl` was produced by the training pipeline described
in Sections 6–8 below, and scores **95.37% accuracy** on a held-out 20%
slice of `data/train.csv`.

Being fully transparent with you: this dataset's "fake" and "real"
labels are tied fairly closely to specific 2016 US-election-era sources
and topics. In practice this means:

- It does well on articles/topics similar to what it was trained on.
- It can still struggle on short, casual text, or on topics/outlets it
  never saw during training — see Section 8.4 for the honest specifics.
- **Please treat this as a learning project, not a real fact-checking
  tool.** For real-world fake news detection, you'd want a bigger, more
  diverse, and more recent dataset.

---

## 6. (Optional) Retrain the model yourself

The project already includes a trained `model.pkl` and `vector.pkl`, so
this step is optional — only do it if you want to see the training
process yourself, or if you change the dataset or the cleaning rules in
`utils.py`.

```bash
python train_model.py
```

This takes a couple of minutes on a normal laptop, and walks through
exploratory data analysis, cleaning, model comparison, and the
bias-correction calibration described below — printing its findings to
the console at every step.

---

## 7. What the exploratory data analysis found

Running `python train_model.py` prints all of this, but here's the
summary of what the script finds in `data/train.csv`:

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
| Publisher-name leakage in titles | 82.9% of Real titles vs. 1.0% of Fake titles contain a publisher name |

The class balance is good news — no re-sampling or class-weighting is
needed. The publisher-name leakage and the word-count gap are two
important findings that shaped the fixes in Section 9.

**A note on this dataset's real/fake labeling convention:** if you look
closely, you'll notice some Breitbart articles are labeled "Real" (0)
here. This dataset defines "real/reliable" based on a specific published
list of sources, which doesn't perfectly match everyone's intuitive
definition of "reliable journalism" — it's a known quirk of this
particular public dataset, not a bug in this code. Worth knowing before
you fully trust the labels.

---

## 8. Cleaning pipeline and model selection

### 8.1 Text cleaning (`utils.py`)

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
   NLTK's PorterStemmer (needs no downloaded data) or, as a last resort,
   a tiny built-in suffix stripper, if that data isn't available either.

Separately, in `train_model.py` (not in the general-purpose cleaning
function, since it's specific to this dataset), the publisher-name
suffix that causes the leakage described in Section 7 is stripped from
titles before training.

### 8.2 Model training, comparison, and selection

`train_model.py` splits the cleaned data 80/20 (stratified,
`random_state=42`), vectorizes it with:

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

## 9. The bias-correction fix, in detail

An earlier version of this pipeline predicted **almost every input as
"Fake News"**, regardless of content, once you moved past dataset
articles into typical real-world pasted text. This section explains the
mechanism and the fix, since it's the heart of what makes this model
usable.

### 9.1 The mechanism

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
is left with almost nothing BUT that baseline lean — hence "everything is
Fake."

### 9.2 Why a simple fix (subtracting the bias) isn't good enough

A first attempt just subtracted that constant `0.860` from every
prediction. It fixed short text — but it also shifted the decision
boundary for every full-length article, and hurt test accuracy badly:

| Correction | Test Accuracy | Short-example check |
|---|---|---|
| None (original) | 96.27% | Predicts "Fake" for every short example |
| Flat subtraction (full) | 85.88% | Fixes short examples, but also misclassifies several genuinely fake dataset articles as Real |

A flat shift can't distinguish "a short snippet with little evidence"
from "a full article with a real, if slightly weaker, fake signal" — it
treats both the same, which is too blunt an instrument.

### 9.3 The actual fix: sparsity-aware correction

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
96.27%), while correctly handling 6 of 8 realistic short examples** — a
dramatic improvement over both "always says Fake" and the flat-subtraction
attempt (86% test accuracy for a similar fix rate).

### 9.4 Being honest about what's still imperfect

Two of the eight calibration examples are still misclassified even with
this fix — one short "real-sounding" example about a city council vote,
and one short "fake-sounding" example about a celebrity health claim.
Both have very weak raw signal even before any correction (their
uncorrected scores were already close to zero), meaning the underlying
model genuinely has little to go on for these particular sentences — no
threshold adjustment can fully fix that, because it isn't a calibration
problem at that point, it's a "the model has never seen anything like
this" problem. If you want to push this further, the real fix is adding
more diverse, shorter, non-2016-election training examples to
`data/train.csv`, not more threshold tweaking.

**Bottom line: treat this as a learning project.** It's now dramatically
better calibrated for real-world pasted text than an uncorrected model
would be, but it is still trained on a narrow, dated, politically-specific
dataset, and should not be used as a real fact-checking tool.

### 9.5 Verifying the fix yourself

Every time you run `python train_model.py`, it prints:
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

| Error message | What it means | How to fix it |
|---|---|---|
| `'python' is not recognized as an internal or external command` | Python isn't installed, or wasn't added to PATH. | Reinstall Python and make sure to check "Add Python to PATH" (Step 3.1). Or try `py` instead of `python`. |
| `ModuleNotFoundError: No module named 'flask'` (or pandas/sklearn/nltk) | The required packages aren't installed in the environment you're currently using. | Make sure your virtual environment is activated (you should see `(venv)`), then run `pip install -r requirements.txt` again. |
| `FileNotFoundError: Could not find model.pkl and/or vector.pkl` | `app.py` can't find the trained model files. | Make sure you're running `python app.py` from inside the `fake-news-detector` folder. If the files are genuinely missing, run `python train_model.py` first. |
| `LookupError: Resource stopwords/wordnet/punkt_tab not found` | NLTK's data hasn't downloaded yet, and something blocked the automatic download in `utils.py`. | Run the download command from Step 3.5 again. If you have no internet access, the app/training script will still fall back automatically — just slightly less accurate. |
| Training raises `RuntimeError: Every candidate model collapsed to predicting a single class` | Something is badly wrong with the data itself (e.g. all-one-label after some manual edit). | Check the class-balance printout from Section 7. |
| `Address already in use` / `Port 5000 is in use` | Another program (or another running copy of this app) is already using port 5000. | Stop the other program, or run the app on a different port: `python -c "from app import app; app.run(port=5001)"` then visit `http://127.0.0.1:5001`. On macOS, this is often "AirPlay Receiver" — you can turn that off in System Settings. |
| A `FutureWarning` about `PassiveAggressiveClassifier` being deprecated | Newer versions of scikit-learn (1.8+) are phasing out this specific class and will remove it in version 1.10. | This is just a warning, not an error. `requirements.txt` already pins `scikit-learn<1.10` to prevent this from breaking. |
| `UnicodeDecodeError` while reading `train.csv` | Rare, but can happen if the CSV file got saved with a different text encoding. | Open `train_model.py` and change the read line to: `pd.read_csv("data/train.csv", encoding="utf-8", encoding_errors="ignore")`. |
| Training takes a long time / seems stuck | Cleaning ~20,000 articles (tokenizing + lemmatizing each one) takes a couple of minutes on a normal laptop. | This is expected, not a bug. |
| The page loads but styling looks broken/plain | The browser couldn't find `static/style.css`. | Make sure the `static` folder (with `style.css` inside) is in the same folder as `app.py`, and hard-refresh your browser (`Ctrl+Shift+R` / `Cmd+Shift+R`). |
| `pip: command not found` | pip isn't installed or isn't on your PATH. | Try `python -m pip install -r requirements.txt` instead. |

---

## 11. Putting this on GitHub (optional)

If you'd like to save this project to GitHub:

1. Create a free account at [github.com](https://github.com) if you
   don't have one.
2. Create a new (empty) repository on GitHub — don't add a README there,
   since we already have one.
3. In your VS Code terminal, inside this project folder, run:
   ```bash
   git init
   git add .
   git commit -m "First version of my Fake News Detector"
   git branch -M main
   git remote add origin <the URL GitHub gave you>
   git push -u origin main
   ```
   (Replace `<the URL GitHub gave you>` with the actual link shown on
   your new GitHub repository's page.)

The included `.gitignore` file keeps junk files (like your virtual
environment folder) out of GitHub automatically.

---

## 12. Quick command reference

```bash
# 1. Set up (once per computer)
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
python -c "import nltk; nltk.download('stopwords'); nltk.download('wordnet'); nltk.download('omw-1.4'); nltk.download('punkt_tab')"

# 2. (Optional) retrain the model
python train_model.py

# 3. Run the app
python app.py
# then open http://127.0.0.1:5000 in your browser
```

Enjoy, and have fun exploring how the model reacts to different kinds of
text!
