"""Tests for music sequence generation and MIDI export."""

from pathlib import Path

import numpy as np
import pretty_midi
import pytest
from music21 import converter

from data_preparation import save_processed_data
from model import train_model
from music_generator import (
    generate_music,
    generate_note_sequence,
    sample_with_temperature,
    tokens_to_midi,
)


def test_sample_with_temperature() -> None:
    probs = np.array([0.1, 0.7, 0.2])
    assert sample_with_temperature(probs, temperature=0.0) == 1
    idx = sample_with_temperature(probs, temperature=1.0, rng=np.random.default_rng(0))
    assert idx in {0, 1, 2}


def test_generate_note_sequence_and_tokens_to_midi(tmp_path: Path) -> None:
    tokens = ["C4|0.5", "D4|0.5", "E4|0.5", "C4.E4.G4|1.0", "G4|0.5", "C5|1.0"]
    token_to_int = {t: i for i, t in enumerate(tokens)}
    int_to_token = {str(i): t for i, t in enumerate(tokens)}

    rng = np.random.default_rng(7)
    X = rng.integers(0, len(tokens), size=(24, 6), dtype=np.int32)
    y = rng.integers(0, len(tokens), size=(24,), dtype=np.int32)

    model_path = tmp_path / "model.keras"
    model, _ = train_model(
        X, y, vocab_size=len(tokens), epochs=1, batch_size=8, model_path=model_path
    )

    generated = generate_note_sequence(
        model=model,
        seed_sequence=X[0],
        int_to_token=int_to_token,
        num_notes=15,
        temperature=1.0,
        seed=123,
    )
    assert len(generated) == 15
    assert all(tok in token_to_int for tok in generated)

    midi_path = tokens_to_midi(generated, output_path=tmp_path / "generated.mid")
    assert midi_path.exists()
    assert midi_path.stat().st_size > 0

    # Verify MIDI validity with both music21 and pretty_midi
    parsed_m21 = converter.parse(str(midi_path))
    assert len(list(parsed_m21.flatten().notes)) > 0

    parsed_pm = pretty_midi.PrettyMIDI(str(midi_path))
    assert len(parsed_pm.instruments) >= 1
    assert sum(len(inst.notes) for inst in parsed_pm.instruments) > 0


def test_consecutive_music_generation(tmp_path: Path) -> None:
    tokens = ["C4|0.5", "E4|0.5", "G4|0.5", "C5|1.0", "F4.A4|0.5"]
    token_to_int = {t: i for i, t in enumerate(tokens)}
    int_to_token = {str(i): t for i, t in enumerate(tokens)}

    rng = np.random.default_rng(11)
    X = rng.integers(0, len(tokens), size=(20, 5), dtype=np.int32)
    y = rng.integers(0, len(tokens), size=(20,), dtype=np.int32)

    data_path = tmp_path / "processed.npz"
    vocab_path = tmp_path / "vocab.json"
    model_path = tmp_path / "model.keras"

    save_processed_data(X, y, token_to_int, int_to_token, data_path, vocab_path)
    train_model(X, y, vocab_size=len(tokens), epochs=1, batch_size=10, model_path=model_path)

    out1, seq1 = generate_music(
        model_path=model_path,
        data_path=data_path,
        vocab_path=vocab_path,
        output_path=tmp_path / "out1.mid",
        num_notes=12,
        seed=1,
    )
    out2, seq2 = generate_music(
        model_path=model_path,
        data_path=data_path,
        vocab_path=vocab_path,
        output_path=tmp_path / "out2.mid",
        num_notes=12,
        seed=2,
    )

    assert out1.exists() and out1.stat().st_size > 0
    assert out2.exists() and out2.stat().st_size > 0
    assert len(seq1) == 12 and len(seq2) == 12


def test_generate_music_missing_model_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        generate_music(
            model_path=tmp_path / "missing.keras",
            data_path=tmp_path / "missing.npz",
            vocab_path=tmp_path / "missing.json",
            output_path=tmp_path / "out.mid",
        )
