from __future__ import annotations

import numpy as np
from gensim.models import FastText

from laftsm.config import (
    FASTTEXT_DIM,
    FASTTEXT_EPOCHS,
    FASTTEXT_MIN_COUNT,
    FASTTEXT_SG,
    FASTTEXT_WINDOW,
    FASTTEXT_WORKERS,
    MAX_SEQ_LEN,
    MODEL_DIR,
)


def train_fasttext(sentences: list[list[str]]) -> FastText:
    return FastText(
        sentences=sentences,
        vector_size=FASTTEXT_DIM,
        window=FASTTEXT_WINDOW,
        min_count=FASTTEXT_MIN_COUNT,
        workers=FASTTEXT_WORKERS,
        sg=FASTTEXT_SG,
        epochs=FASTTEXT_EPOCHS,
        max_n=6,
        min_n=3,
        bucket=100000,
    )


def get_sequence_matrix(
    token_lists: list[list[str]],
    model: FastText,
    max_length: int = MAX_SEQ_LEN,
) -> np.ndarray:
    """Build a (N, T, D) float32 embedding matrix from tokenised queries.

    Known-vocabulary tokens use direct array indexing; OOV tokens fall back to
    FastText's subword composition via model.wv[token].
    """
    sequences = np.zeros((len(token_lists), max_length, model.vector_size), dtype=np.float32)
    kti = model.wv.key_to_index
    vecs = model.wv.vectors
    for i, tokens in enumerate(token_lists):
        for j, token in enumerate(tokens[:max_length]):
            idx = kti.get(token)
            sequences[i, j] = vecs[idx] if idx is not None else model.wv[token]
    return sequences


def build_padding_mask(token_lists: list[list[str]], max_length: int = MAX_SEQ_LEN) -> np.ndarray:
    mask = np.zeros((len(token_lists), max_length), dtype=bool)
    for i, tokens in enumerate(token_lists):
        mask[i, : min(len(tokens), max_length)] = True
    return mask


def save_model(model: FastText, filename: str = "modified_sql_fasttext_model.bin") -> None:
    model.save(str(MODEL_DIR / filename))


def load_model(filename: str = "modified_sql_fasttext_model.bin") -> FastText:
    return FastText.load(str(MODEL_DIR / filename))
