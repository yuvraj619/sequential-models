"""Embedding layers and token-to-vector lookup utilities."""


class Embedding:
    """Trainable embedding matrix for source or target tokens."""

    def __init__(self, vocab_size, embedding_dim):
        pass

    def forward(self, token_ids):
        pass

    def backward(self, d_embeddings, token_ids):
        pass
