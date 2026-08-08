<<<<<<< HEAD
# Sentiment Analysis — TF-IDF vs BiLSTM

Two sentiment classifiers built and compared head-to-head: a classic
TF-IDF + Logistic Regression baseline, and a BiLSTM built from scratch
in PyTorch (own vocabulary + embedding layer, no pretrained weights).

## Problem

Classify short review-style text as positive or negative sentiment,
and answer the practical question every NLP engineer faces early on:
*is the extra complexity of a neural model actually worth it here?*

## Data

`src/generate_data.py` builds a **~1,260-example labeled dataset**
combinatorially (multiple domains × sentiment phrases × negation
patterns), then deliberately degrades it toward real-world difficulty:
- ~20% mild/ambiguous examples ("was okay, nothing special") instead of
  only clear-cut ones
- ~20% random character-swap typos, simulating noisy user text
- 4% random label noise, simulating annotation error

This is a **synthetic dataset**, built for full offline reproducibility.
See "Using a real dataset" below to swap in IMDB/Yelp reviews for a
stronger portfolio result.

## Results

| Model | Accuracy | F1 |
|---|---|---|
| TF-IDF + Logistic Regression | **93.7%** | 0.937 |
| BiLSTM (from scratch) | 92.5% | 0.926 |

**Takeaway:** on a dataset this size (~1,000 training examples), the
simpler linear model matched or slightly beat the LSTM — a real and
common result, not a bug. Neural sequence models need considerably more
data to earn their extra complexity; this is exactly the kind of
model-selection judgment call worth being able to explain in an
interview.

## Project structure

```
├── src/
│   ├── generate_data.py   # dataset generator
│   ├── train_tfidf.py     # baseline: TF-IDF + LogisticRegression
│   └── train_lstm.py       # BiLSTM: custom vocab, embeddings, training loop
├── tests/
│   └── test_models.py
├── models/                 # saved models + metrics (generated)
└── requirements.txt
```

## Run locally

```bash
pip install -r requirements.txt
python src/generate_data.py
python src/train_tfidf.py
python src/train_lstm.py
pytest tests/ -v
```

## Using a real dataset

Drop a CSV with `text,label` columns (label: 1=positive, 0=negative)
at `data/sentiment.csv` — e.g. the Kaggle IMDB 50K Reviews or Yelp
Polarity datasets — and skip `generate_data.py`. No other code changes
needed; both training scripts read from that same file.

## What I'd improve with more time

- Pretrained embeddings (GloVe/fastText) or a small transformer
  (DistilBERT) as a third comparison point
- Cross-validation instead of a single train/test split
- Error analysis notebook on misclassified examples
- Confidence calibration (temperature scaling)
=======
# p3_sentiment_nlp
>>>>>>> 411454d76084767bca2a89c11530133f73a40d5b
