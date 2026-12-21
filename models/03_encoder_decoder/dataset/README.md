# English–French Parallel Corpus

The encoder–decoder chapter uses an English–French parallel sentence corpus distributed by ManyThings.org in tab-separated Anki format. Each example pairs an English sentence with its French translation.

## Dataset source

- **Provider:** ManyThings.org
- **Dataset page:** https://www.manythings.org/anki/
- **Direct download:** https://www.manythings.org/anki/fra-eng.zip
- **Archive:** `fra-eng.zip`
- **Extracted file:** `fra.txt`

## File in this repository

The extracted `fra.txt` file is included in this directory.

```text
models/
└── 03_encoder_decoder/
    └── dataset/
        ├── README.md
        └── fra.txt
```

The committed file is approximately 36.2 MB.

## Data format

The file is tab-separated. The first column contains the English source sentence and the second column contains the French target sentence. Some records may include an additional attribution or metadata field after the sentence pair.

For translation experiments, use the first two columns and do not treat the attribution field as part of either sentence.

## Loading the sentence pairs

Run the following from the repository root:

```python
import pandas as pd

data_path = "models/03_encoder_decoder/dataset/fra.txt"

pairs = pd.read_csv(
    data_path,
    sep="\\t",
    header=None,
    usecols=[0, 1],
    names=["english", "french"]
)

print(pairs.head())
print(pairs.shape)
```

## Preparing data for the model

The source and target languages require separate vocabularies. The model input pipeline converts each sentence into token IDs and uses special tokens for padding, unknown words, and the beginning and end of target sequences.

The data split should be created before fitting the vocabularies so that validation and test examples do not influence vocabulary construction. Padding should be excluded from the training loss.

The raw corpus is the starting point for preprocessing; tokenization, filtering, vocabulary limits, sequence lengths, and split details belong with the actual experiment so that the exact choices can be recorded.
