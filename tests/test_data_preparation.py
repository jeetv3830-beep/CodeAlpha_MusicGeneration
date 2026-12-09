"""Tests for MIDI loading and preprocessing."""

from pathlib import Path

import numpy as np
import pytest
from music21 import chord, note, stream

from data_preparation import (
    extract_notes_from_midi,
    load_midi_file,
    load_processed_data,
    prepare_sequences,
    preprocess_dataset,
)


def _create_sample_midi(path: Path, num_notes: int = 20) -> Path:
    """Create a valid sample piano MIDI file for testing."""
    s = stream.Stream()
    pitches = ["C4", "D4", "E4", "F4", "G4", "A4", "B4", "C5"]
    for i in range(num_notes):
        if i % 5 == 0:
            c = chord.Chord(["C4", "E4", "G4"])
            c.quarterLength = 0.5
            s.append(c)
        else:
            n = note.Note(pitches[i % len(pitches)])
            n.quarterLength = 0.5
            s.append(n)
    s.write("midi", fp=str(path))
    return path


def test_load_midi_file_success(tmp_path: Path) -> None:
    midi_path = _create_sample_midi(tmp_path / "sample.mid")
    score = load_midi_file(midi_path)
    assert score is not None
    assert len(list(score.flatten().notes)) > 0


def test_load_midi_file_missing(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_midi_file(tmp_path / "does_not_exist.mid")


def test_invalid_midi_handling(tmp_path: Path) -> None:
    bad_path = tmp_path / "corrupt.mid"
    bad_path.write_bytes(b"NOT_A_VALID_MIDI_FILE")

    with pytest.raises(ValueError):
        load_midi_file(bad_path)

    # extract_notes_from_midi should gracefully skip invalid files
    assert extract_notes_from_midi(bad_path) == []


def test_prepare_sequences_and_preprocess_caching(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    _create_sample_midi(raw_dir / "piece1.mid", num_notes=25)
    _create_sample_midi(raw_dir / "piece2.mid", num_notes=25)

    data_path = tmp_path / "processed.npz"
    vocab_path = tmp_path / "vocab.json"

    X, y, token_to_int, int_to_token = preprocess_dataset(
        raw_dir=raw_dir,
        data_path=data_path,
        vocab_path=vocab_path,
        sequence_length=10,
        max_files=5,
        force=True,
    )

    assert X.ndim == 2
    assert X.shape[1] == 10
    assert y.ndim == 1
    assert len(X) == len(y)
    assert len(token_to_int) == len(int_to_token)
    assert data_path.exists()
    assert vocab_path.exists()

    # Subsequent call without force should load from cache
    X2, y2, t2i2, i2t2 = preprocess_dataset(
        raw_dir=raw_dir,
        data_path=data_path,
        vocab_path=vocab_path,
        sequence_length=10,
        force=False,
    )
    assert np.array_equal(X, X2)
    assert np.array_equal(y, y2)
    assert t2i2 == token_to_int
    assert i2t2 == int_to_token


def test_preprocess_missing_dataset_raises(tmp_path: Path) -> None:
    empty_dir = tmp_path / "empty_raw"
    empty_dir.mkdir()
    with pytest.raises(FileNotFoundError):
        preprocess_dataset(
            raw_dir=empty_dir,
            data_path=tmp_path / "processed.npz",
            vocab_path=tmp_path / "vocab.json",
            force=True,
        )


def test_prepare_sequences_too_short_raises() -> None:
    with pytest.raises(ValueError):
        prepare_sequences(["C4|0.5", "D4|0.5"], sequence_length=5)


def test_load_processed_data_missing_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_processed_data(
            data_path=tmp_path / "missing.npz",
            vocab_path=tmp_path / "missing.json",
        )
