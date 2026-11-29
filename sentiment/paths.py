from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RAW_TWEETS = ROOT / "datasets" / "raw" / "tweets.csv"
FROZEN_TWEETS = ROOT / "datasets" / "processed" / "tweets_with_splits.csv"
BUNDLED_MODELS = ROOT / "models" / "bundled"
TRAINED_MODELS = ROOT / "models" / "trained"
