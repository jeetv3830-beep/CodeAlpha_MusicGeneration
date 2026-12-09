"""Music sequence generation using the trained LSTM model and MIDI export."""

from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
from music21 import chord, instrument, note, stream, tempo

from config import (
    DEFAULT_GENERATION_LENGTH,
    DEFAULT_TEMPERATURE,
    MODEL_PATH,
    OUTPUTS_DIR,
    PROCESSED_DATA_PATH,
    VOCAB_PATH,
    ensure_directories,
)
from data_preparation import load_processed_data
from model import load_trained_model


def sample_with_temperature(
    probabilities: np.ndarray,
    temperature: float = DEFAULT_TEMPERATURE,
    rng: Optional[np.random.Generator] = None,
) -> int:
    """Sample a token index from a probability distribution using temperature scaling."""
    preds = np.asarray(probabilities, dtype=np.float64)
    if preds.ndim != 1 or preds.size == 0:
        raise ValueError("probabilities must be a non-empty 1D array.")

    if temperature <= 0:
        return int(np.argmax(preds))

    generator = rng if rng is not None else np.random.default_rng()
    preds = np.maximum(preds, 1e-10)
    scaled_logits = np.log(preds) / float(temperature)
    scaled_logits -= np.max(scaled_logits)
    exp_preds = np.exp(scaled_logits)
    probs = exp_preds / np.sum(exp_preds)
    return int(generator.choice(len(probs), p=probs))


def generate_note_sequence(
    model,
    seed_sequence: np.ndarray,
    int_to_token: dict[str, str],
    num_notes: int = DEFAULT_GENERATION_LENGTH,
    temperature: float = DEFAULT_TEMPERATURE,
    seed: Optional[int] = None,
) -> list[str]:
    """Autoregressively generate note/chord tokens from a seed sequence."""
    if num_notes <= 0:
        raise ValueError(f"num_notes must be > 0, got {num_notes}.")

    pattern = np.asarray(seed_sequence, dtype=np.int32).flatten()
    if pattern.size == 0:
        raise ValueError("seed_sequence must not be empty.")

    rng = np.random.default_rng(seed)
    generated_tokens: list[str] = []

    for _ in range(num_notes):
        predictions = model.predict(pattern[np.newaxis, :], verbose=0)[0]
        next_idx = sample_with_temperature(
            predictions, temperature=temperature, rng=rng
        )
        token = int_to_token.get(str(next_idx))
        if token is None:
            raise KeyError(f"Predicted token index {next_idx} missing from vocabulary.")
        generated_tokens.append(token)
        pattern = np.append(pattern[1:], next_idx)

    return generated_tokens


def tokens_to_midi(
    tokens: list[str],
    output_path: Path,
    tempo_bpm: int = 100,
) -> Path:
    """Convert generated 'pitch|duration' tokens into a playable MIDI file."""
    if not tokens:
        raise ValueError("Cannot create a MIDI file from an empty token list.")

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    midi_stream = stream.Stream()
    midi_stream.append(instrument.Piano())
    midi_stream.append(tempo.MetronomeMark(number=tempo_bpm))

    offset = 0.0
    for token in tokens:
        if "|" in token:
            pitch_part, dur_part = token.split("|", 1)
            try:
                dur = float(dur_part)
            except ValueError:
                dur = 0.5
        else:
            pitch_part = token
            dur = 0.5

        if "." in pitch_part:
            notes_in_chord = []
            for pitch_name in pitch_part.split("."):
                try:
                    n = note.Note(pitch_name)
                    n.storedInstrument = instrument.Piano()
                    notes_in_chord.append(n)
                except Exception:
                    continue
            if notes_in_chord:
                new_chord = chord.Chord(notes_in_chord)
                new_chord.quarterLength = dur
                new_chord.offset = offset
                midi_stream.append(new_chord)
        else:
            try:
                new_note = note.Note(pitch_part)
                new_note.quarterLength = dur
                new_note.offset = offset
                new_note.storedInstrument = instrument.Piano()
                midi_stream.append(new_note)
            except Exception:
                continue

        offset += dur

    midi_stream.write("midi", fp=str(out_path))
    if not out_path.exists() or out_path.stat().st_size == 0:
        raise RuntimeError(f"Failed to write valid MIDI file to '{out_path}'.")
    return out_path


def generate_music(
    model_path: Path = MODEL_PATH,
    data_path: Path = PROCESSED_DATA_PATH,
    vocab_path: Path = VOCAB_PATH,
    output_path: Optional[Path] = None,
    num_notes: int = DEFAULT_GENERATION_LENGTH,
    temperature: float = DEFAULT_TEMPERATURE,
    seed: Optional[int] = None,
) -> tuple[Path, list[str]]:
    """Load the trained LSTM model, generate new music, and save it as a MIDI file."""
    ensure_directories()

    model = load_trained_model(model_path=model_path)
    X, _, _, int_to_token = load_processed_data(
        data_path=data_path, vocab_path=vocab_path
    )
    if len(X) == 0:
        raise ValueError("Processed sequences X are empty.")

    rng = np.random.default_rng(seed)
    seed_index = int(rng.integers(0, len(X)))
    seed_sequence = X[seed_index]

    tokens = generate_note_sequence(
        model=model,
        seed_sequence=seed_sequence,
        int_to_token=int_to_token,
        num_notes=num_notes,
        temperature=temperature,
        seed=seed,
    )

    if output_path is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        output_path = OUTPUTS_DIR / f"generated_piano_{timestamp}.mid"

    saved_path = tokens_to_midi(tokens, output_path=output_path)
    return saved_path, tokens
