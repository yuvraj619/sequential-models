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

The following metrics were recovered from saved outputs in the corresponding Jupyter notebooks. Validation and test metrics are labelled separately and should not be treated as directly equivalent.

### IMDb sentiment classification

| Model | Dataset split | Best/final checkpoint | Accuracy | Loss |
|---|---:|---|---:|---:|
| Vanilla RNN | 5,000 validation samples | Epoch 12 (best validation accuracy) | **74.80% validation** | 0.6544 validation loss |
| LSTM | 7,500 test samples | Best checkpoint selected at Epoch 2 | **81.57% test** | 0.3986 test loss |

**Vanilla RNN additional results**

- Epochs completed: 30.
- Epoch 12 training accuracy: 78.09%.
- Epoch 12 validation accuracy: 74.80%.
- Epoch 30 training accuracy: 86.55%.
- Epoch 30 validation accuracy: 67.84%.
- The widening train/validation performance gap indicates overfitting in the later epochs.
- A completed test-set evaluation is not present in the notebook, so no RNN test accuracy is reported.

**LSTM test-set metrics**

| Metric | Result |
|---|---:|
| Test accuracy | **81.57%** |
| Precision | 82.23% |
| Recall | 80.56% |
| F1-score | 81.38% |
| Test loss | 0.3986 |

The LSTM was trained for five epochs. Its best validation checkpoint was selected at Epoch 2, with validation accuracy of 82.15% and validation loss of 0.4063. The test metrics above were calculated using that saved checkpoint.

**Comparison note:** The RNN used 40,000 training, 5,000 validation, and 5,000 test samples. The LSTM used 35,000 training, 7,500 validation, and 7,500 test samples. Since the splits differ, this is an informative project-level comparison rather than a strictly controlled benchmark.

### English–French Encoder–Decoder

| Metric | Result |
|---|---|
| Training status | Interrupted during the first epoch |
| Training loss | Not available |
| Validation loss | Not available |
| Token accuracy | Not available |
| Translation quality / BLEU | Not evaluated |

The notebook contains a `KeyboardInterrupt` during the first training epoch. Although token-level loss and accuracy calculations are implemented, no completed training or reliable final evaluation is recorded. The Encoder–Decoder therefore remains an incomplete experiment rather than a successful translation model.

### Overall status

- **Vanilla RNN:** implemented and trained; best recorded validation accuracy of 74.80%.
- **LSTM:** implemented and trained; recorded test accuracy of 81.57%.
- **Encoder–Decoder:** implementation and training experiment started, but training was interrupted and evaluation remains incomplete.
