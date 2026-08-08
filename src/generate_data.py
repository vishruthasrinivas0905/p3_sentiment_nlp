"""
Generates a labeled sentiment-classification dataset by combining
templates, subjects, and sentiment-bearing phrases across multiple
domains (movies, products, restaurants, services), with negation and
intensifier variants to avoid trivial pattern memorization.

NOTE: this is a synthetic/templated dataset, built so the project runs
fully offline with no external download. For a resume-strength result,
swap in a real dataset (e.g. IMDB reviews or Yelp Polarity from Kaggle) —
just drop a CSV with `text,label` columns into data/real_reviews.csv and
point train.py at it (see README "Using a real dataset" section).
"""
import random

import pandas as pd

random.seed(42)

SUBJECTS = [
    "the movie", "this film", "the product", "this laptop", "the restaurant",
    "this app", "the service", "the hotel room", "this book", "the phone",
    "the customer support", "this course", "the delivery", "the software",
    "this album", "the game", "the coffee", "this camera", "the flight",
    "the concert",
]

POSITIVE_PHRASES = [
    "was absolutely fantastic", "exceeded my expectations", "was a great experience",
    "worked perfectly", "was really impressive", "made me so happy",
    "was worth every penny", "was outstanding", "surprised me in the best way",
    "was smooth and enjoyable", "was top notch", "felt premium and well made",
    "was a pleasure to use", "was excellent from start to finish",
    "was beautifully done", "left me thoroughly satisfied",
]

NEGATIVE_PHRASES = [
    "was a complete disappointment", "fell short of expectations", "was a waste of money",
    "kept breaking down", "was really frustrating", "made me regret buying it",
    "was not worth the price", "was terrible", "let me down badly",
    "was clunky and annoying", "was mediocre at best", "felt cheap and poorly made",
    "was a pain to deal with", "was bad from start to finish",
    "was poorly executed", "left me thoroughly disappointed",
]

INTENSIFIERS = ["", "honestly, ", "to be fair, ", "overall, ", "in my opinion, ", "surprisingly, "]

NEGATION_TEMPLATES_POS = [
    "{subj} was not bad at all, in fact it {pos}",
    "I didn't expect much but {subj} {pos}",
    "{subj} wasn't disappointing — it {pos}",
]

NEGATION_TEMPLATES_NEG = [
    "{subj} was not good, it {neg}",
    "I expected better but {subj} {neg}",
    "{subj} wasn't great — it {neg}",
]

# Deliberately ambiguous/mild phrasing — low-signal examples that force
# the model to rely on weak cues rather than obvious keywords, closer to
# real-world review data than clean-cut examples.
MILD_POSITIVE = [
    "{subj} was okay, nothing special but I'd probably use it again",
    "{subj} did the job, no real complaints",
    "{subj} was decent, better than I feared",
    "not perfect, but {subj} got the job done fine",
]
MILD_NEGATIVE = [
    "{subj} was okay I guess, but I probably wouldn't bother again",
    "{subj} did the job but left a lot to be desired",
    "{subj} was decent at first, then things went downhill",
    "not terrible, but {subj} really didn't impress me",
]


def inject_typo(text: str) -> str:
    """Randomly swaps two adjacent characters in one word — simulates
    the noisy, imperfect text found in real user-generated reviews."""
    words = text.split()
    idx = random.randrange(len(words))
    w = words[idx]
    if len(w) > 3:
        i = random.randrange(1, len(w) - 2)
        w = w[:i] + w[i + 1] + w[i] + w[i + 2:]
        words[idx] = w
    return " ".join(words)


def make_example(sentiment: str) -> str:
    subj = random.choice(SUBJECTS)
    intensifier = random.choice(INTENSIFIERS)
    roll = random.random()

    if sentiment == "positive":
        if roll < 0.20:
            text = random.choice(MILD_POSITIVE).format(subj=subj)
        elif roll < 0.40:
            template = random.choice(NEGATION_TEMPLATES_POS)
            text = template.format(subj=subj, pos=random.choice(POSITIVE_PHRASES))
        else:
            text = f"{intensifier}{subj} {random.choice(POSITIVE_PHRASES)}."
    else:
        if roll < 0.20:
            text = random.choice(MILD_NEGATIVE).format(subj=subj)
        elif roll < 0.40:
            template = random.choice(NEGATION_TEMPLATES_NEG)
            text = template.format(subj=subj, neg=random.choice(NEGATIVE_PHRASES))
        else:
            text = f"{intensifier}{subj} {random.choice(NEGATIVE_PHRASES)}."

    if random.random() < 0.2:
        text = inject_typo(text)

    return text[0].upper() + text[1:]


def generate_dataset(n_per_class=750, label_noise=0.04):
    rows = []
    for _ in range(n_per_class):
        rows.append({"text": make_example("positive"), "label": 1})
        rows.append({"text": make_example("negative"), "label": 0})
    df = pd.DataFrame(rows).drop_duplicates(subset="text").sample(frac=1, random_state=42).reset_index(drop=True)

    # Simulate real-world annotation noise (mislabeled examples), common
    # in any crowd-sourced/scraped sentiment dataset.
    n_flip = int(len(df) * label_noise)
    flip_idx = df.sample(n=n_flip, random_state=7).index
    df.loc[flip_idx, "label"] = 1 - df.loc[flip_idx, "label"]

    return df


if __name__ == "__main__":
    df = generate_dataset()
    df.to_csv("data/sentiment.csv", index=False)
    print(f"Generated {len(df)} unique examples. Class balance:\n{df['label'].value_counts()}")
