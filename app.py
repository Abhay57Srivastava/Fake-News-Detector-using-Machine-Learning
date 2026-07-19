"""
app.py
------
This is the web application. It:
  1. Loads the trained model.pkl and vector.pkl files (created earlier by
     running train_model.py).
  2. Shows a web page where you can paste a news article.
  3. When you click "Predict", it cleans your text, converts it to
     numbers using the same TF-IDF vectorizer used during training, and
     asks the trained model whether the text looks like Fake News or
     Real News.
  4. Shows the result back on the page.

HOW TO RUN THIS FILE:
    python app.py

Then open this address in your web browser:
    http://127.0.0.1:5000
"""

import pickle
import os
from flask import Flask, render_template, request

from utils import clean_text

# ---------------------------------------------------------------------------
# Create the Flask application
# ---------------------------------------------------------------------------
app = Flask(__name__)

MODEL_PATH = "model.pkl"
VECTOR_PATH = "vector.pkl"

# ---------------------------------------------------------------------------
# Load the trained model and vectorizer ONCE, when the server starts.
# Loading them here (instead of on every request) makes predictions fast.
# ---------------------------------------------------------------------------
if not os.path.exists(MODEL_PATH) or not os.path.exists(VECTOR_PATH):
    raise FileNotFoundError(
        "Could not find model.pkl and/or vector.pkl.\n"
        "Please run 'python train_model.py' first to create these files, "
        "then run 'python app.py' again."
    )

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

with open(VECTOR_PATH, "rb") as f:
    vectorizer = pickle.load(f)


# ---------------------------------------------------------------------------
# Route: Home page (shows the empty form)
# ---------------------------------------------------------------------------
@app.route("/", methods=["GET"])
def home():
    # render_template looks for this file inside the "templates" folder.
    return render_template("index.html", result=None, news_text="")


# ---------------------------------------------------------------------------
# Route: Predict (called when the user clicks the "Predict" button)
# ---------------------------------------------------------------------------
@app.route("/predict", methods=["POST"])
def predict():
    # Get the text the user pasted into the text box on the web page.
    news_text = request.form.get("news_text", "")

    if not news_text or not news_text.strip():
        # If the user clicked Predict without typing anything, show a
        # friendly message instead of crashing.
        return render_template(
            "index.html",
            result="Please paste some news text first.",
            news_text=news_text,
        )

    # 1. Clean the text using the exact same function used in training.
    cleaned = clean_text(news_text)

    # 2. Convert the cleaned text into numbers using the trained vectorizer.
    vectorized_text = vectorizer.transform([cleaned])

    # 3. Ask the trained model to make a prediction.
    #    label 1 = Fake News, label 0 = Real News (matches our dataset).
    prediction = model.predict(vectorized_text)[0]

    result = "🚫 Fake News" if prediction == 1 else "✅ Real News"

    return render_template("index.html", result=result, news_text=news_text)


# ---------------------------------------------------------------------------
# Start the web server
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # debug=True automatically reloads the server when you edit the code,
    # and shows helpful error messages in the browser. Turn this to False
    # if you ever put this app on a real public server.
    app.run(debug=True)
