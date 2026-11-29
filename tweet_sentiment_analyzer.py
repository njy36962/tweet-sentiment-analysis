"""Train the Random Forest on the frozen tweet split."""

import argparse

import joblib
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from sentiment.paths import FROZEN_TWEETS, RAW_TWEETS, TRAINED_MODELS


SPLITS = ("train", "validation", "test")
NUMERICAL_FEATURES = [
    "Polarity",
    "Subjectivity",
    "vaderCompound",
    "positiveWordCount",
    "negativeWordCount",
]


def load_frozen_tweets():
    tweets = pd.read_csv(FROZEN_TWEETS)
    if set(tweets["split"]) != set(SPLITS):
        raise ValueError("The frozen CSV must contain train, validation, and test rows.")
    if tweets.groupby("group_id")["split"].nunique().gt(1).any():
        raise ValueError("A duplicate group crosses splits in the frozen CSV.")
    tweets["Sentiment"] = tweets["Sentiment"].str.title()
    return tweets


def partition(tweets):
    return {name: tweets.loc[tweets["split"].eq(name)] for name in SPLITS}


def model_inputs(features, tfidf):
    numerical = csr_matrix(features[NUMERICAL_FEATURES].to_numpy())
    return hstack((numerical, tfidf), format="csr")


def run_benchmark(name, splits, features, save_model=False):
    train = splits["train"]
    train_features = features.loc[train["Text"]]

    encoder = LabelEncoder()
    y_train = encoder.fit_transform(train["Sentiment"])
    vectorizer = TfidfVectorizer()
    tfidf_train = vectorizer.fit_transform(train_features["cleanedText"])
    model = RandomForestClassifier(random_state=42, n_jobs=-1)

    print(f"\n{name} | Training on {len(train):,} tweets", flush=True)
    model.fit(model_inputs(train_features, tfidf_train), y_train)

    for split_name, rows in splits.items():
        if split_name == "train":
            continue
        evaluation_features = features.loc[rows["Text"]]
        inputs = model_inputs(
            evaluation_features, vectorizer.transform(evaluation_features["cleanedText"])
        )
        expected = encoder.transform(rows["Sentiment"])
        predicted = model.predict(inputs)
        print(f"{split_name.title()} | {len(rows):,} tweets")
        if "group_id" in rows:
            overlap = rows["group_id"].isin(train["group_id"]).sum()
            print(f"Rows sharing a duplicate group with training: {overlap:,}")
        print(classification_report(
            expected, predicted, labels=range(len(encoder.classes_)),
            target_names=encoder.classes_, digits=4, zero_division=0,
        ), flush=True)

    if save_model:
        TRAINED_MODELS.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, TRAINED_MODELS / "sentiment_model.joblib")
        joblib.dump(vectorizer, TRAINED_MODELS / "tfidf_vectorizer.joblib")
        joblib.dump(encoder, TRAINED_MODELS / "label_encoder.joblib")
        print(f"Saved frozen-split artifacts in {TRAINED_MODELS}", flush=True)


def comparison_cases(frozen):
    raw = pd.read_csv(RAW_TWEETS).dropna().drop_duplicates()
    old_train, old_test = train_test_split(raw, test_size=0.2, random_state=42)
    train_text = old_train["Text"].str.casefold().str.split().str.join(" ")
    test_text = old_test["Text"].str.casefold().str.split().str.join(" ")
    overlap = test_text.isin(train_text).sum()
    print(f"Legacy test rows with normalized text in training: {overlap:,}")

    rowwise = frozen.copy()
    # Shuffle assignments within each label to preserve every split's class counts.
    for _, assignments in frozen.groupby("Sentiment")["split"]:
        rowwise.loc[assignments.index, "split"] = assignments.sample(
            frac=1, random_state=42
        ).to_numpy()
    return [
        ("Original random 80/20 split", {"train": old_train, "test": old_test}),
        ("Matched row-wise split", partition(rowwise)),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--compare", action="store_true", help="Also run the legacy and matched row-wise splits"
    )
    args = parser.parse_args()

    frozen = load_frozen_tweets()
    cases = [("Frozen grouped split", partition(frozen))]
    if args.compare:
        cases.extend(comparison_cases(frozen))

    from sentiment.text_processing import extract_features

    texts = pd.concat(
        rows["Text"] for _, splits in cases for rows in splits.values()
    ).unique()
    print(f"Extracting features for {len(texts):,} distinct texts", flush=True)
    features = pd.DataFrame(
        (extract_features(text) for text in texts),
        columns=["cleanedText", *NUMERICAL_FEATURES],
        index=texts,
    )
    for index, (name, splits) in enumerate(cases):
        run_benchmark(name, splits, features, save_model=index == 0)


if __name__ == "__main__":
    main()
