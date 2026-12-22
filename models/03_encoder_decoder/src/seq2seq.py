"""Encoder–Decoder sequence-to-sequence model."""


class Seq2Seq:
    """Connects the encoder, decoder, embeddings, and output projection."""

    def __init__(self, encoder, decoder, source_embedding, target_embedding):
        pass

    def forward(self, source_ids, target_input_ids, source_mask=None):
        pass

    def backward(self, d_logits):
        pass
