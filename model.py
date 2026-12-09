"""LSTM neural network architecture, training, and persistence."""

import random
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import tensorflow as tf

from config import (
    BATCH_SIZE,
    DROPOUT_RATE,
    EMBEDDING_DIM,
    EPOCHS,
    LEARNING_RATE,
    LSTM_UNITS,
    MODEL_PATH,
    RANDOM_SEED,
    SEQUENCE_LENGTH,
    ensure_directories,
)


def set_random_seed(seed: int = RANDOM_SEED) -> None:
    """Set random seeds across Python, NumPy, and TensorFlow for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def build_lstm_model(
    vocab_size: int,
    sequence_length: int = SEQUENCE_LENGTH,
    embedding_dim: int = EMBEDDING_DIM,
    lstm_units: int = LSTM_UNITS,
    dropout_rate: float = DROPOUT_RATE,
    learning_rate: float = LEARNING_RATE,
) -> tf.keras.Model:
    """Build and compile an Embedding + stacked LSTM model for music generation."""
    if vocab_size <= 1:
        raise ValueError(f"vocab_size must be > 1, got {vocab_size}.")
    if sequence_length <= 0:
        raise ValueError(f"sequence_length must be > 0, got {sequence_length}.")

    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(sequence_length,)),
            tf.keras.layers.Embedding(input_dim=vocab_size, output_dim=embedding_dim),
            tf.keras.layers.LSTM(lstm_units, return_sequences=True),
            tf.keras.layers.Dropout(dropout_rate),
            tf.keras.layers.LSTM(lstm_units),
            tf.keras.layers.Dropout(dropout_rate),
            tf.keras.layers.Dense(vocab_size, activation="softmax"),
        ]
    )

    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    model.compile(
        optimizer=optimizer,
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


class _EpochProgressCallback(tf.keras.callbacks.Callback):
    """Forward per-epoch training metrics to an optional UI/progress callback."""

    def __init__(
        self,
        total_epochs: int,
        callback_fn: Optional[Callable[[int, int, float, float], None]],
    ) -> None:
        super().__init__()
        self.total_epochs = total_epochs
        self.callback_fn = callback_fn

    def on_epoch_end(self, epoch: int, logs: Optional[dict] = None) -> None:
        if self.callback_fn is None:
            return
        logs = logs or {}
        loss = float(logs.get("loss", 0.0))
        acc = float(logs.get("accuracy", 0.0))
        self.callback_fn(epoch + 1, self.total_epochs, loss, acc)


def train_model(
    X: np.ndarray,
    y: np.ndarray,
    vocab_size: int,
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
    model_path: Path = MODEL_PATH,
    seed: int = RANDOM_SEED,
    epoch_callback: Optional[Callable[[int, int, float, float], None]] = None,
) -> tuple[tf.keras.Model, dict[str, list[float]]]:
    """Train the LSTM model on prepared sequences and save it to disk."""
    if len(X) == 0 or len(y) == 0:
        raise ValueError("Training data X and y must not be empty.")
    if len(X) != len(y):
        raise ValueError("Training data X and y must have the same number of samples.")

    ensure_directories()
    model_path.parent.mkdir(parents=True, exist_ok=True)
    set_random_seed(seed)

    sequence_length = int(X.shape[1])
    model = build_lstm_model(
        vocab_size=vocab_size,
        sequence_length=sequence_length,
    )

    callbacks = []
    if epoch_callback is not None:
        callbacks.append(_EpochProgressCallback(epochs, epoch_callback))

    history = model.fit(
        X,
        y,
        epochs=epochs,
        batch_size=min(batch_size, len(X)),
        shuffle=True,
        callbacks=callbacks,
        verbose=1,
    )

    model.save(model_path)
    return model, {k: [float(v) for v in vals] for k, vals in history.history.items()}


def load_trained_model(model_path: Path = MODEL_PATH) -> tf.keras.Model:
    """Load a saved Keras LSTM model from disk."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Trained model not found at '{path}'. Please train the model first."
        )
    return tf.keras.models.load_model(path)
