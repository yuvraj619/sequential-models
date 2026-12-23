# Model Chapters

This repository is limited to three recurrent sequence-model chapters.

| Folder | Architecture | Main task | Status |
|---|---|---|---|
| `01_rnn/` | Vanilla Recurrent Neural Network | IMDb sentiment classification | Implemented |
| `02_lstm/` | Long Short-Term Memory | IMDb sentiment classification | Implemented |
| `03_encoder_decoder/` | LSTM Encoder–Decoder | English-to-French translation | Experimental; unsuccessful so far |

## Chapter contents

A chapter may contain the following, depending on what is useful:

- **Jupyter notebooks:** derivations, tensor-shape checks, implementation, training, evaluation, plots, and discussion.
- **mathematics/:** mathematical derivations and supporting notes.
- **dataset/:** dataset source, preprocessing instructions, and prepared files where appropriate.
- **checkpoints/:** saved parameters when useful.
- **README.md:** goals, dataset source, run instructions, measured results, and limitations.

The notebook is the main learning document. NumPy implementations and manual gradients are useful for understanding model internals; PyTorch implementations can demonstrate practical training workflows.

The Encoder–Decoder chapter is retained as an experimental record. Its translation results were not satisfactory, and its implementation requires further debugging and improvement. See its README for details.
