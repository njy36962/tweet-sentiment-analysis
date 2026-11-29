# Random Forest split comparison

The trainer uses the saved train, validation, and test assignments in [tweets_with_splits.csv](../datasets/processed/tweets_with_splits.csv). It checks that each detected duplicate group stays within one split. The TF-IDF vectorizer, label encoder, and forest fit on the training rows.

```sh
python tweet_sentiment_analyzer.py --compare
```

The run used Python 3.12.4, scikit-learn 1.7.0, SciPy 1.15.3, NumPy 2.1.3, pandas 2.3.1, NLTK 3.10.3, TextBlob 0.19.0, and joblib 1.5.1. Preprocessing used the installed NLTK corpora. All three runs used 100 trees, seed 42, the same TF-IDF and five numeric features, and sparse storage for the feature matrix. The [split audit](tweet_split_audit.md) records the input and split file hashes.

## Results

| Split method | Labels | Train rows | Test rows | Validation macro-F1 | Test macro-F1 | Test accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original random 80/20 | 4 | 15,038 | 3,760 | — | 89.44% | 89.49% |
| Matched row-wise | 3 | 9,111 | 3,044 | 88.57% | 87.45% | 87.58% |
| Frozen grouped | 3 | 9,111 | 3,044 | 90.71% | 90.88% | 90.93% |

The original run recreates the previous random split after dropping missing and exactly repeated rows. It includes the Irrelevant label. Of its test tweets, 113 had matching training text after normalizing case and whitespace.

The matched row-wise run shuffles split assignments within each label on the same filtered corpus. This preserves every split's class counts and produced 214 test tweets whose detected duplicate group also appeared in training. The frozen test had zero such tweets. The two tests contain different tweets, so the 3.43-point macro-F1 gap describes this run.

## Frozen test by sentiment

| Sentiment | Precision | Recall | F1 | Tweets |
| --- | ---: | ---: | ---: | ---: |
| Negative | 90.85% | 91.82% | 91.33% | 1,027 |
| Neutral | 95.50% | 85.58% | 90.27% | 867 |
| Positive | 88.12% | 94.17% | 91.05% | 1,150 |

The frozen run's model, vectorizer, and label encoder are saved under `models/trained/`.
