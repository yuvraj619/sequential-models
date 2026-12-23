# 03 — LSTM Encoder–Decoder

<aside>
**Experiment status: unsuccessful / incomplete**

This implementation did not achieve satisfactory English-to-French translation accuracy. It is retained as a learning experiment, not presented as a successful translation system. The current code may contain implementation or training issues and requires further debugging, validation, and improvement before its results can be considered reliable.
</aside>

## 1. Objective

The goal of this chapter was to build an LSTM-based sequence-to-sequence model for English-to-French translation using NumPy. The project was intended to provide a from-scratch understanding of how an encoder reads a source sequence and how a decoder generates a target sequence.

The model was built from an LSTM cell, trainable token embeddings, an encoder, a decoder, a vocabulary projection, a sequence loss, backpropagation through time, and an Adam optimizer.

## 2. Architecture

The source sequence is:

[
X=(x_1,x_2,ldots,x_T)
]

and the target sequence is:

[
Y=(y_1,y_2,ldots,y_{T'})
]

The source and target lengths may differ.

### Encoder

The LSTM encoder processes source tokens in order:

[
(h_t^{enc},c_t^{enc}) =
operatorname{LSTM}_{enc}
(e_t,h_{t-1}^{enc},c_{t-1}^{enc})
]

where (e_t) is the embedding of source token (x_t).

### State transfer

The final encoder hidden and cell states initialize the decoder:

[
h_0^{dec}=h_T^{enc},qquad
c_0^{dec}=c_T^{enc}
]

This is a fixed-context encoder–decoder. The decoder does not dynamically revisit all encoder outputs.

### Decoder

The decoder consumes the start-of-sequence token and then generates target tokens autoregressively:

[
(h_t^{dec},c_t^{dec}) =
operatorname{LSTM}_{dec}
(E_{dec}[y_{t-1}],h_{t-1}^{dec},c_{t-1}^{dec})
]

The vocabulary distribution is:

[
P(y_tmid X,y_{<t}) =
operatorname{Softmax}(W_yh_t^{dec}+b_y)
]

During training, teacher forcing supplies the correct previous target token. During inference, the model must use its own previous prediction.

## 3. Dataset

The experiment used the English–French parallel corpus from ManyThings:

- Source: https://www.manythings.org/anki/
- Task: English-to-French sentence translation.
- The preparation pipeline normalized text, tokenized punctuation separately, added special tokens, built vocabularies from training data, and created train, validation, and test splits.

The prepared dataset and vocabulary files are stored under `dataset/processed/`. Refer to [dataset/README.md](dataset/README.md) for the source and preparation details.

## 4. Implementation

The notebooks were organized to build the model progressively:

1. `01_data_preparation.ipynb` — dataset inspection, preprocessing, vocabulary creation, and splits.
2. `02_lstm_cell.ipynb` — NumPy LSTM forward and backward operations.
3. `03_embeddings.ipynb` — trainable source and target embeddings.
4. `04_encoder.ipynb` — LSTM encoder.
5. `05_decoder.ipynb` — LSTM decoder and vocabulary projection.
6. `06_seq2seq.ipynb` — encoder–decoder integration.
7. `07_loss_and_optimizer.ipynb` — sequence loss and optimizer components.
8. `08_training.ipynb` — batched training and validation experiment.
9. `09_translation_inference.ipynb` — reserved for translation inference work.

## 5. Outcome and limitations

**The experiment was not successful as a translation model.** We did not obtain satisfactory translation accuracy or establish that the model could reliably translate unseen English sentences into French. The implementation should therefore be considered an incomplete experimental baseline.

The training process was also prohibitively slow in its initial full-dataset configuration. A smaller training and validation subset and larger batch size were introduced for a faster feasibility experiment. This was intended to check whether the training pipeline could make progress, not to establish final model performance.

Possible areas requiring investigation include:

- correctness of the LSTM backward pass and gradient flow through the encoder and decoder;
- masking and handling of padded source and target tokens;
- initialization, optimization stability, and learning-rate choices;
- vocabulary size and rare-word handling;
- training duration and batch-size trade-offs;
- inference implementation and decoding strategy;
- evaluation using held-out examples and suitable translation metrics.

These are investigation points, not confirmed causes of the poor outcome. Further tests, including numerical gradient checks and controlled small-batch overfitting tests, are needed before attributing the failure to a specific component.

No final accuracy claim is made here because a reliable, completed evaluation was not established.

## 6. What was learned

Despite the unsuccessful translation outcome, the work provided practical experience with:

- preparing paired sequence data and separate vocabularies;
- implementing LSTM forward and backward passes in NumPy;
- embedding lookup and embedding-gradient accumulation;
- passing encoder states to a decoder;
- teacher-forced sequence training;
- masking padding tokens in sequence loss;
- batching, progress monitoring, validation metrics, checkpointing, and early stopping concepts.

The unsuccessful result is documented deliberately so that the repository distinguishes an educational implementation attempt from a validated model.

## 7. Future work

The next iteration should first validate the implementation on a tiny subset that the model should be able to overfit. Then verify gradients numerically, inspect masking, and benchmark batch throughput. Only after those checks should training be scaled up and translation quality evaluated on the held-out test set.

## References

1. Cho, K., et al. (2014). Learning Phrase Representations using RNN Encoder–Decoder for Statistical Machine Translation. https://arxiv.org/abs/1406.1078
2. Sutskever, I., Vinyals, O., & Le, Q. V. (2014). Sequence to Sequence Learning with Neural Networks. https://arxiv.org/abs/1409.3215
