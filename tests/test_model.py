"""Tests for LSTM model architecture, training, and loading."""

from pathlib import Path

import numpy as np
import pytest

from model import build_lstm_model, load_trained_model, train_model


def test_build_lstm_model_dimensions() -> None:
    vocab_size = 20
    seq_len = 12
    model = build_lstm_model(vocab_size=vocab_size, sequence_length=seq_len)

    assert model.input_shape == (None, seq_len)
    assert model.output_shape == (None, vocab_size)

    sample_input = np.zeros((2, seq_len), dtype=np.int32)
    preds = model.predict(sample_input, verbose=0)
    assert preds.shape == (2, vocab_size)
    assert np.allclose(preds.sum(axis=1), 1.0, atol=1e-5)


def test_train_and_load_model(tmp_path: Path) -> None:
    vocab_size = 12
    seq_len = 8
    rng = np.random.default_rng(42)
    X = rng.integers(0, vocab_size, size=(32, seq_len), dtype=np.int32)
    y = rng.integers(0, vocab_size, size=(32,), dtype=np.int32)

    model_path = tmp_path / "test_model.keras"
    epoch_logs = []

    model, history = train_model(
        X,
        y,
        vocab_size=vocab_size,
        epochs=1,
        batch_size=16,
        model_path=model_path,
        epoch_callback=lambda ep, tot, loss, acc: epoch_logs.append((ep, tot, loss, acc)),
    )

    assert model_path.exists()
    assert "loss" in history
    assert len(epoch_logs) == 1

    loaded = load_trained_model(model_path=model_path)
    assert loaded.input_shape == model.input_shape
    assert loaded.output_shape == model.output_shape


def test_load_trained_model_missing_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_trained_model(model_path=tmp_path / "missing_model.keras")
