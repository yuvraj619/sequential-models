# 02 — Long Short-Term Memory (LSTM)

## 1. Why was LSTM needed?

A vanilla RNN carries information through a hidden state, but learning relationships across many time steps can be difficult. During backpropagation through time, gradients pass through repeated recurrent operations. They may vanish or explode, and vanishing gradients make it especially hard for the network to learn which information from far back in the sequence should influence the current prediction.

LSTM was designed to provide a more controlled path for information and gradients through time. It introduces a cell state and gates that regulate what to forget, what new information to write, and what information to expose as the hidden state.

## 2. A brief history

Long Short-Term Memory was introduced by Sepp Hochreiter and Jürgen Schmidhuber in 1997. The original architecture used memory cells and gates to help preserve error flow over long time intervals.

The architecture evolved after its introduction. In particular, Gers, Schmidhuber, and Cummins introduced the forget gate in 2000, allowing the cell to learn when old memory should be reset. The modern LSTM commonly taught and implemented includes input, forget, and output gates, together with a candidate cell update.

LSTM became widely used in language modeling, speech recognition, handwriting recognition, and sequence prediction before attention-based models and Transformers became dominant in many language tasks.

## 3. Core architecture

At each time step, an LSTM receives the current input \(x_t\), previous hidden state \(h_{t-1}\), and previous cell state \(c_{t-1}\). It computes gates that control the cell-state update.

The standard equations used in this chapter are:

\[
f_t=\sigma(W_f x_t+U_f h_{t-1}+b_f)
\]

\[
i_t=\sigma(W_i x_t+U_i h_{t-1}+b_i)
\]

\[
\tilde c_t=\tanh(W_c x_t+U_c h_{t-1}+b_c)
\]

\[
c_t=f_t\odot c_{t-1}+i_t\odot\tilde c_t
\]

\[
o_t=\sigma(W_o x_t+U_o h_{t-1}+b_o)
\]

\[
h_t=o_t\odot\tanh(c_t)
\]

Here, \(\sigma\) is the sigmoid function and \(\odot\) denotes element-wise multiplication.

## 4. What the gates do

- **Forget gate \(f_t\):** controls how much of the previous cell state is retained.
- **Input gate \(i_t\):** controls how much candidate information is written into the cell state.
- **Candidate cell \(\tilde c_t\):** proposes new information for the memory.
- **Cell state \(c_t\):** carries the LSTM's longer-term memory.
- **Output gate \(o_t\):** controls how much of the cell state is exposed through the hidden state.
- **Hidden state \(h_t\):** carries the current exposed representation and is used by later recurrent steps and task-specific output layers.

The cell state creates a more direct additive route through time than the vanilla RNN's repeated nonlinear hidden-state update. This can improve gradient flow, although it does not guarantee that gradients never vanish or explode.

## 5. What LSTM improved — and what remains difficult

**Improvements over a vanilla RNN**
- Gates allow the network to learn when to retain, overwrite, or expose information.
- The cell state provides a path for carrying information over longer intervals.
- LSTM often learns longer dependencies more effectively than a vanilla RNN.

**Remaining limitations**
- Recurrent steps are still sequential, so computation across time is difficult to parallelize.
- LSTMs have more parameters and computation than vanilla RNNs.
- Very long sequences can still be challenging, and training can remain expensive.
- A single recurrent state may be an insufficient interface when a decoder needs to access different parts of a long input sequence. Attention-based encoder–decoder models address this issue in a later chapter.

## 6. What we will implement

This chapter follows the vanilla RNN chapter and develops an LSTM for IMDb movie-review sentiment classification.

- `dataset/` — dataset source and download instructions.
- `mathematics/` — mathematical derivation of the LSTM forward pass, loss, backpropagation through time (BPTT), and parameter updates.
- `01_lstm_from_scratch.ipynb` — NumPy implementation and numerical gradient verification.

The implementation uses the modern LSTM architecture with input, forget, and output gates; candidate memory; cell-state and hidden-state updates.

## 7. Mathematical derivation

The derivation is available in:

- [LSTM mathematical derivation](mathematics/derivation.md)

It covers the LSTM equations, sequence-level classification, cross-entropy, BPTT, shared parameter gradients, and gradient-descent updates.

## 8. Dataset

The LSTM chapter uses the IMDb movie-review sentiment dataset, matching the RNN chapter so that the architectures can be compared on the same task and data source.

See [dataset/README.md](dataset/README.md) for download and loading instructions.

## 9. Completion checklist

- [x] Mathematical derivation documented.
- [ ] NumPy forward pass implemented.
- [ ] NumPy BPTT implemented.
- [ ] Analytical gradients checked numerically.
- [ ] Model trained on IMDb.
- [ ] Validation and held-out test evaluation completed.
- [ ] Actual metrics and experiment details documented.

## References

1. Hochreiter, S., & Schmidhuber, J. (1997). Long Short-Term Memory. *Neural Computation*, 9(8), 1735–1780. https://doi.org/10.1162/neco.1997.9.8.1735
2. Gers, F. A., Schmidhuber, J., & Cummins, F. (2000). Learning to Forget: Continual Prediction with LSTM. *Neural Computation*, 12(10), 2451–2471. https://doi.org/10.1162/089976600300015015
3. Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 10: Sequence Modeling: Recurrent and Recursive Nets. https://www.deeplearningbook.org/
