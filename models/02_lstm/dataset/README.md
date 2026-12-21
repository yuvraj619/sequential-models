# IMDb Movie Review Dataset

The LSTM chapter uses the IMDb movie-review dataset for binary sentiment classification. It is the same dataset source used in the vanilla RNN chapter, allowing the two architectures to be studied on a common task.

## Dataset source

- **Dataset:** IMDb Dataset of 50K Movie Reviews
- **Download page:** https://zenodo.org/records/7928582
- **File:** `IMDB Dataset.csv`
- **Size:** approximately 66 MB
- **Records:** 50,000 labeled reviews

Download the CSV from the source page. The raw CSV is not stored in this repository; keep a local copy in this directory when running the chapter.

## Expected file location

```text
models/
└── 02_lstm/
    └── dataset/
        ├── README.md
        └── IMDB Dataset.csv
```

## Data format

The CSV contains two fields:

| Column | Description |
|---|---|
| `review` | Text of the movie review |
| `sentiment` | Sentiment label, positive or negative |

## Loading the dataset

Run the following from the repository root:

```python
import pandas as pd

data_path = "models/02_lstm/dataset/IMDB Dataset.csv"
df = pd.read_csv(data_path)

print(df.head())
print(df.shape)
print(df["sentiment"].value_counts())
```

## Relationship to the RNN chapter

The RNN and LSTM chapters use the same dataset source. Keep preprocessing and data-splitting choices consistent when comparing their results, and document any differences in the experiment itself.

## Repository note

The dataset file is intentionally kept out of Git because it is approximately 66 MB. This README records its source, expected location, and format so the experiment can be reproduced locally.
