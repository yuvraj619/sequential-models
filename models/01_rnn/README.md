# 01 — Recurrent Neural Network (RNN)

## 1. Why sequence models?

Many machine-learning problems involve data whose order carries meaning: text, speech, sensor measurements, and time series. A standard feed-forward network processes a fixed-size input and does not naturally maintain information from earlier time steps. A sequence model needs a mechanism for carrying information forward as new elements arrive.

A recurrent neural network (RNN) addresses this by reusing the same transformation at every time step and maintaining a hidden state. The hidden state acts as a running representation of the sequence seen so far.

## 2. A brief history

Early recurrent ideas appeared in neural-network research before the modern deep-learning era. In 1990, Jeffrey Elman introduced a simple recurrent network in which a context layer carried the previous hidden activation into the next time step. This made it possible for a network to learn patterns that depend on sequence order.

RNNs became a natural choice for language, speech, and time-series tasks because they could process variable-length sequences one element at a time. Later work explored more capable recurrent units, including gated architectures such as LSTM, designed to address the difficulty of learning long-range dependencies.

## 3. The core idea

For an input sequence
\[
x_1,x_2,\ldots,x_T,
\]
the vanilla RNN updates its hidden state at each time step:

\[
h_t = \phi(W_{xh}x_t + W_{hh}h_{t-1}+b_h)
\]

where:
- \(x_t\) is the input at time step \(t\);
- \(h_{t-1}\) is the previous hidden state;
- \(h_t\) is the updated hidden state;
- \(W_{xh}\) and \(W_{hh}\) are shared weight matrices;
- \(b_h\) is the bias;
- \(\phi\) is a nonlinear activation, commonly tanh.

The same weights are reused at every time step. This is what allows the model to accept sequences of different lengths.

For a classification task, a prediction can be made from the final hidden state:

\[
\hat y = \operatorname{Softmax}(W_{hy}h_T+b_y)
\]

Other tasks can produce an output at every time step.

## 4. What a vanilla RNN improved — and what it did not solve

**What it made possible**
- It incorporated sequence order into the computation.
- It carried information from earlier inputs through a recurrent hidden state.
- It reused parameters across time steps.
- It could process variable-length sequences.

**Important limitations**
- **Vanishing gradients:** during backpropagation through time, repeated multiplication by recurrent Jacobians can make gradients shrink, making distant time steps difficult to learn from.
- **Exploding gradients:** the same repeated products can make gradients grow, destabilizing training. Gradient clipping is a common practical safeguard.
- **Long-term memory:** a single hidden state must carry relevant information forward, and a vanilla RNN often struggles to preserve useful signals over long intervals.
- **Sequential computation:** time steps depend on earlier hidden states, limiting parallelism across the sequence.

These limitations motivated gated recurrent architectures, especially LSTM and GRU. LSTM is the next chapter in this repository.

## 5. Important concepts in this chapter

- **Hidden state:** the recurrent representation passed from one time step to the next.
- **Parameter sharing:** the same recurrent weights are used at every time step.
- **Unrolling:** viewing the recurrent computation as a chain of time-step operations.
- **Backpropagation through time (BPTT):** applying the chain rule through the unrolled sequence to compute parameter gradients.
- **Sequence length:** the number of time steps processed; it can vary between examples.
- **Gradient clipping:** limiting gradient magnitude to reduce instability from exploding gradients.

## 6. What we will implement

This chapter develops a vanilla RNN for IMDb movie-review sentiment classification.

1. Explain the recurrent update and tensor shapes.
2. Derive the forward pass step by step.
3. Derive the loss and backpropagation through time.
4. Implement a small RNN in NumPy and verify gradients numerically.
5. Train an RNN in PyTorch on IMDb sentiment classification.
6. Evaluate on held-out test data and record actual results.
7. Add focused tests for shapes and numerical behavior.

## 7. Planned notebooks

- `01_rnn_from_scratch.ipynb` — mathematical derivation, NumPy implementation, and manual gradient checks.
- `02_rnn_pytorch.ipynb` — PyTorch implementation, training, and evaluation.

## 8. Planned data interface

A data-loading module may be added when implementation begins. It should document the source, preprocessing, vocabulary/tokenization, sequence truncation, and split strategy.

## 9. Completion checklist

- [ ] Mathematical derivation and notation are documented.
- [ ] NumPy implementation passes numerical gradient checks.
- [ ] PyTorch implementation trains reproducibly.
- [ ] Validation is used for model selection.
- [ ] Test metrics are calculated on held-out data.
- [ ] Runtime, parameter count, and relevant hardware details are recorded.
- [ ] Tests and run instructions are included.

## References

1. Elman, J. L. (1990). Finding Structure in Time. *Cognitive Science*, 14(2), 179–211. https://doi.org/10.1207/s15516709cog1402_1
2. Bengio, Y., Simard, P., & Frasconi, P. (1994). Learning Long-Term Dependencies with Gradient Descent is Difficult. *IEEE Transactions on Neural Networks*, 5(2), 157–166. https://doi.org/10.1109/72.279181
3. Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 10: Sequence Modeling: Recurrent and Recursive Nets. https://www.deeplearningbook.org/
