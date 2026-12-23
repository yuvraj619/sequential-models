# Sequential Models

A hands-on study of three recurrent sequence-model architectures: vanilla RNN, LSTM, and LSTM-based Encoder–Decoder.

The goal is to understand each architecture mathematically, implement it from first principles, train it on real data where practical, and document the results honestly.

## Repository scope

This repository contains only these three model chapters:

1. **Vanilla RNN** — recurrent sequence processing and sequence classification.
2. **LSTM** — gated recurrent networks and long-term dependencies.
3. **Encoder–Decoder** — conditional sequence-to-sequence generation using an LSTM encoder and decoder.

## Repository map

```text
sequential-models/
├── README.md
├── requirements.txt
├── .gitignore
├── docs/
│   ├── notation.md
│   └── development_hardware.md
├── datasets/
│   └── README.md
├── models/
│   ├── README.md
│   ├── 01_rnn/
│   ├── 02_lstm/
│   └── 03_encoder_decoder/
└── results/
    └── README.md
```

## Chapter approach

Each model chapter may contain:

- `README.md` — architecture overview, dataset, run instructions, results, and limitations.
- Jupyter notebooks — mathematical explanation, implementation, training, evaluation, and inference.
- `mathematics/` — derivation notes and supporting PDFs.
- `dataset/` — dataset instructions and locally prepared data where appropriate.
- `checkpoints/` — model checkpoints when they are useful and suitable for version control.

The NumPy-from-scratch and PyTorch versions will be included where educationally useful. Not every chapter needs every subfolder.

## Dataset plan

- **IMDb movie reviews:** sentiment classification for the RNN and LSTM chapters.
- **English–French parallel sentences:** sequence-to-sequence translation for the Encoder–Decoder chapter.

Dataset sources, loading instructions, and notes are maintained in [datasets/README.md](datasets/README.md). Check source terms before redistributing datasets.

## Development hardware

The primary development machine and practical resource constraints are documented in [docs/development_hardware.md](docs/development_hardware.md). Individual experiments should record the hardware and software actually used.

## Setup

Clone the repository, open a terminal in the repository root, and run:

```bash
python -m pip install -r requirements.txt
jupyter notebook
```

## Working principles

- Use Jupyter for learning, implementation, training, and visualizations.
- Keep train, validation, and test data separate.
- Document dataset sources and licenses.
- Record actual experiment results only after running experiments.
- Be explicit about limitations, unsuccessful experiments, and code that still needs improvement.
- Do not commit credentials or large downloaded datasets.

## Model results and status

The project covers three models. Based on the completed model work so far, two models are counted as successful and one model was unsuccessful.

| Model | Outcome | Accuracy |
|---|---|---|
| Vanilla RNN | Successful | Not recorded in the repository |
| LSTM | Successful | Not recorded in the repository |
| Encoder | Unsuccessful — the implementation did not work properly and did not produce a reliable translation model | Not available; no reliable final evaluation was completed |

**Summary:** 2 successful models and 1 unsuccessful model. Accuracy values are not included because verified final metrics are not currently recorded in the repository. They should be added only after checking the corresponding completed evaluation outputs.
