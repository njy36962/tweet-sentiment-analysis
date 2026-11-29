from pathlib import Path

import pandas as pd

splits = {'train': 'train.csv', 'validation': 'val.csv'}
df = pd.read_csv("hf://datasets/mohanrj/MYBully/" + splits["train"])
output_path = Path(__file__).resolve().parents[1] / "datasets" / "raw" / "mybully_train.csv"
df[["Tweet", "Sentiment"]].to_csv(output_path, index=False)
