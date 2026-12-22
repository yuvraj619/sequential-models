"""LSTM decoder with teacher-forced training and autoregressive inference."""


class Decoder:
    """Generates target-language token distributions."""

    def __init__(self, input_size, hidden_size, vocab_size):
        pass

    def forward(self, target_input_ids, h_initial, c_initial):
        pass

    def backward(self, d_logits):
        pass

    def generate(self, start_token_id, h_initial, c_initial, end_token_id, max_length):
        pass
