# Datasets: sources and Jupyter access

This file lists the datasets used by the model chapters and explains how to load them. Large source datasets should generally be downloaded or cached locally rather than committed to Git.

## 1. IMDb movie reviews — RNN and LSTM

- Dataset page: https://huggingface.co/datasets/stanfordnlp/imdb
- Library: Hugging Face Datasets (`datasets` Python package)
- Task: binary sentiment classification.

Install the loader package in the same Python environment used by Jupyter:

```python
%pip install datasets
```

Then in a notebook:

```python
from datasets import load_dataset

imdb = load_dataset("stanfordnlp/imdb")
train_data = imdb["train"]
test_data = imdb["test"]

print(train_data[0])
print("Train rows:", len(train_data))
print("Test rows:", len(test_data))
```

Create a validation split from the training portion only; keep the official test split untouched until final evaluation.

## 2. English–French parallel sentences — Encoder–Decoder

- Dataset/source page: https://www.manythings.org/anki/
- Direct English–French text file: https://www.manythings.org/anki/fra-eng.zip
- Task: translate a source sentence into a target sentence.

Download the archive from the source page or direct link, extract it locally, and point the notebook's data-loading code at the extracted text file. Review the source's terms and attribution before redistribution.

## Where files live on your computer

After cloning this repository, use a repository-relative local path:

```text
sequential-models/
└── datasets/
    └── data/                 # local downloads; ignored by Git
        └── english_french/
```

The `datasets/data/` directory is intentionally excluded by `.gitignore`. The IMDb loader typically caches downloaded files in Hugging Face's local cache unless you explicitly set a cache directory.

## Good experimental practice

- Keep train, validation, and test sets separate.
- Fit learned preprocessing (such as a vocabulary) on training data only.
- Fix and record random seeds where applicable.
- Document versions, filtering, sequence length, tokenization, and split details.
- Check source terms and licensing; a public download link does not automatically mean the dataset can be republished freely.
- Never commit private data, credentials, or large downloaded datasets.
