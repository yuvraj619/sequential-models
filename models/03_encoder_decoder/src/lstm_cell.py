"""Reusable LSTM cell used by the encoder and decoder."""


class LSTMCell:
    """One LSTM recurrent cell (single time step)."""

    def __init__(self, input_size, hidden_size):
        pass

    def forward(self, x, h_prev, c_prev):
        pass

    def backward(self, dh_next, dc_next, cache):
        pass
