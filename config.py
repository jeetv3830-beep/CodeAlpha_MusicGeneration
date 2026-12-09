"""Configuration settings for the AI Music Generation project."""

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RAW_MIDI_DIR = DATA_DIR / "raw"
PROCESSED_DATA_PATH = DATA_DIR / "processed_sequences.npz"

MODELS_DIR = BASE_DIR / "models"
MODEL_PATH = MODELS_DIR / "lstm_music_model.keras"
VOCAB_PATH = MODELS_DIR / "vocab.json"

OUTPUTS_DIR = BASE_DIR / "outputs"

# Dataset configuration (MAESTRO v3.0.0 MIDI-only)
DATASET_NAME = "MAESTRO v3.0.0 (MIDI-only)"
DATASET_URL = (
    "https://storage.googleapis.com/magentadata/datasets/maestro/v3.0.0/"
    "maestro-v3.0.0-midi.zip"
)
DATASET_LICENSE = "CC BY-NC-SA 4.0"

# Data preparation parameters
MAX_MIDI_FILES = int(os.getenv("MAX_MIDI_FILES", "25"))
MAX_NOTES_PER_FILE = int(os.getenv("MAX_NOTES_PER_FILE", "600"))
SEQUENCE_LENGTH = int(os.getenv("SEQUENCE_LENGTH", "50"))

# Model & training hyperparameters (tuned for laptop CPU)
EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM", "64"))
LSTM_UNITS = int(os.getenv("LSTM_UNITS", "128"))
DROPOUT_RATE = float(os.getenv("DROPOUT_RATE", "0.2"))
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "64"))
EPOCHS = int(os.getenv("EPOCHS", "15"))
LEARNING_RATE = float(os.getenv("LEARNING_RATE", "0.001"))
RANDOM_SEED = int(os.getenv("RANDOM_SEED", "42"))

# Music generation defaults
DEFAULT_GENERATION_LENGTH = int(os.getenv("DEFAULT_GENERATION_LENGTH", "200"))
DEFAULT_TEMPERATURE = float(os.getenv("DEFAULT_TEMPERATURE", "1.0"))


def ensure_directories() -> None:
    """Create required project directories if they do not exist."""
    for directory in (DATA_DIR, RAW_MIDI_DIR, MODELS_DIR, OUTPUTS_DIR):
        directory.mkdir(parents=True, exist_ok=True)
