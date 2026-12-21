# 03 — LSTM Encoder–Decoder

## 1. Why was the encoder–decoder architecture needed?

Many sequence tasks map one sequence to another, and the input and output do not necessarily have the same length. Examples include machine translation, summarization, and conversational response generation.

A standard sequence classifier usually produces one fixed prediction from an input sequence. It does not, by itself, define how to generate a target sequence token by token when the target length is unknown and may differ from the source length.

The encoder–decoder architecture separates the task into two roles:
- an **encoder** reads the source sequence and builds a representation of it;
- a **decoder** uses that representation to generate the target sequence one token at a time.

This gives a model a way to learn conditional sequence generation.

## 2. A brief history

Encoder–decoder ideas became prominent in neural machine translation research in 2014. Cho and colleagues introduced a recurrent encoder–decoder framework for learning phrase representations and evaluating them in statistical machine translation. In the same year, Sutskever, Vinyals, and Le presented a sequence-to-sequence model using deep LSTMs to map an input sequence to an output sequence.

The Sutskever et al. model encoded the source sentence into a fixed-dimensional representation and conditioned an LSTM decoder on that representation. Their experiments also showed the importance of reversing the source sentence order in their setup and used beam search for output generation.

A major limitation of the fixed-vector approach is that one vector must summarize the entire source sequence. Bahdanau, Cho, and Bengio later proposed an attention-based approach that lets the decoder use a weighted combination of encoder annotations rather than relying only on one fixed context vector. Attention is outside the scope of this first implementation and will be studied separately.

## 3. Core architecture

Let the source sequence be:

\[
X=(x_1,x_2,\ldots,x_T)
\]

and the target sequence be:

\[
Y=(y_1,y_2,\ldots,y_{T'})
\]

The lengths \(T\) and \(T'\) can differ.

### Encoder

The encoder processes the source tokens in order. With an LSTM encoder:

\[
(h_t^{enc},c_t^{enc})=
\operatorname{LSTM}_{enc}
(e_t,h_{t-1}^{enc},c_{t-1}^{enc})
\]

where \(e_t\) is the embedding of source token \(x_t\). After the final source token, the encoder has final states \(h_T^{enc}\) and \(c_T^{enc}\).

### Context and state transfer

In the fixed-vector formulation, the final encoder representation acts as the context for the decoder. In the paper's description, the final encoder hidden state is the fixed representation:

\[
v=h_T^{enc}
\]

For our educational implementation, we initialize both decoder states from the corresponding encoder states:

\[
h_0^{dec}=h_T^{enc},\qquad
c_0^{dec}=c_T^{enc}
\]

Transferring the cell state as well is an implementation choice for our LSTM-to-LSTM model; it should not be confused with claiming that the original paper specifies this exact two-state transfer.

### Decoder

The decoder begins with a special start-of-sequence token (SOS). At each step it consumes the previous target token and updates its LSTM state:

\[
(h_t^{dec},c_t^{dec})=
\operatorname{LSTM}_{dec}
(E_{dec}[y_{t-1}],h_{t-1}^{dec},c_{t-1}^{dec})
\]

An output projection and softmax produce a distribution over the target vocabulary:

\[
P(y_t\mid X,y_{<t})=
\operatorname{Softmax}(W_yh_t^{dec}+b_y)
\]

The decoder generates tokens until it emits the end-of-sequence token (EOS), or a maximum output length is reached.

## 4. Conditional sequence probability

The model factorizes the probability of the complete target sequence autoregressively:

\[
P(Y\mid X)=
\prod_{t=1}^{T'}P(y_t\mid X,y_1,\ldots,y_{t-1})
\]

The training objective is to maximize the probability of the correct target sequence. Equivalently, training minimizes the negative log-likelihood:

\[
\mathcal L=-\sum_{t=1}^{T'}
\log P(y_t\mid X,y_{<t})
\]

Padding positions must be excluded from the loss when batches contain target sequences of different lengths.

## 5. Important concepts

- **Sequence-to-sequence (seq2seq):** learning a mapping from an input sequence to an output sequence.
- **Encoder:** processes the source sequence and creates its representation.
- **Decoder:** generates the target sequence conditionally and autoregressively.
- **Fixed context vector:** a fixed-dimensional summary of the source sequence used to condition the decoder.
- **SOS and EOS:** special tokens marking the beginning and end of a target sequence.
- **Teacher forcing:** during training, the decoder receives the correct previous target token as its next input.
- **Autoregressive generation:** during inference, the decoder feeds its own previous prediction into the next step.
- **Exposure bias:** the mismatch between training on correct previous tokens and inference on model-generated tokens.
- **Greedy decoding:** selects the highest-probability token at each step.
- **Beam search:** keeps multiple partial candidate sequences while searching for a high-probability output.
- **Attention:** a mechanism that allows the decoder to access source representations dynamically instead of depending only on one fixed vector.

## 6. What the fixed-vector encoder–decoder improved — and what it did not solve

**What it made possible**
- It handled source and target sequences with different lengths.
- It separated source encoding from target generation.
- It trained both components jointly using a conditional sequence-level objective.
- It enabled end-to-end neural machine translation without requiring a separately engineered phrase table.

**Limitations**
- The fixed context vector can become an information bottleneck, especially for long source sequences.
- Errors during autoregressive inference can accumulate because the decoder consumes its own predictions.
- Greedy decoding can miss a better complete sequence; beam search can explore multiple candidates but costs more computation.
- The decoder still generates sequentially, one token at a time.

Attention addresses the fixed-context bottleneck and is a natural next step after this chapter.

## 7. Our implementation scope

This chapter studies sequence-to-sequence learning using two LSTMs for English-to-French translation:
- one encoder LSTM;
- one decoder LSTM;
- a fixed context representation;
- no attention in the first implementation.

We will begin with a single-layer NumPy model so that the mathematics and data flow remain explicit. This is an educational simplification, not a reproduction of the original paper's four-layer LSTM architecture.

Our implementation transfers both final encoder hidden and cell states to the decoder. The paper's fixed representation is described in terms of the final encoder hidden state; keep this distinction clear when comparing the implementation with the paper.

## 8. Dataset

The task uses an English–French parallel sentence dataset. See [dataset/README.md](dataset/README.md) for the selected source, download instructions, and expected file format.

The raw corpus is not a model-ready tensor dataset. The preparation notebook will inspect the tab-separated records, use the English and French sentence fields, build separate vocabularies, add special tokens, and create training, validation, and test splits.

## 9. Chapter structure

- `dataset/` — dataset source, download instructions, and preprocessing notes.
- `mathematics/` — derivation of the sequence-to-sequence objective, encoder, decoder, teacher forcing, and backpropagation.
- `src/` — reusable NumPy implementation of the encoder, decoder, and complete sequence-to-sequence model.
- `notebooks/` — Jupyter notebooks for data preparation, implementation, training, evaluation, and inference.
- `checkpoints/` — saved model parameters and vocabulary artifacts generated during training.

## 10. Planned notebooks

1. `01_data_preparation.ipynb` — inspect, clean, tokenize, and prepare the English–French parallel corpus.
2. `02_encoder_decoder_numpy.ipynb` — implement and train the NumPy encoder–decoder model.
3. `03_translation_inference.ipynb` — load the saved model and test custom English sentences.

## 11. Planned work

1. Study the original sequence-to-sequence formulation in Sutskever et al. (2014).
2. Derive the encoder and decoder equations using the LSTM cell developed in the previous chapter.
3. Define the source and target vocabularies, special tokens, and sequence handling.
4. Implement the encoder in NumPy.
5. Implement the autoregressive decoder in NumPy.
6. Connect both components into a sequence-to-sequence model.
7. Implement teacher-forced training and sequence-level cross-entropy.
8. Implement inference with greedy decoding, then compare with beam search.
9. Evaluate translations on a held-out test split and document actual results.

## 12. Completion checklist

- [ ] Original paper and model formulation reviewed.
- [ ] Mathematical derivation documented.
- [ ] English–French dataset documented and prepared.
- [ ] NumPy encoder implemented.
- [ ] NumPy decoder implemented.
- [ ] Encoder–decoder integration implemented.
- [ ] Training and inference implemented.
- [ ] Held-out evaluation completed and actual metrics recorded.

## References

1. Cho, K., van Merriënboer, B., Gulcehre, C., Bahdanau, D., Bougares, F., Schwenk, H., & Bengio, Y. (2014). Learning Phrase Representations using RNN Encoder–Decoder for Statistical Machine Translation. https://arxiv.org/abs/1406.1078
2. Sutskever, I., Vinyals, O., & Le, Q. V. (2014). Sequence to Sequence Learning with Neural Networks. *Advances in Neural Information Processing Systems*. https://arxiv.org/abs/1409.3215
3. Bahdanau, D., Cho, K., & Bengio, Y. (2014). Neural Machine Translation by Jointly Learning to Align and Translate. https://arxiv.org/abs/1409.0473
