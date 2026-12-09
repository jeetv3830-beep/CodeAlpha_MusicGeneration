"""Dataset downloading and MIDI preprocessing using music21."""

import json
import logging
import zipfile
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import requests
from music21 import chord, converter, note

from config import (
    DATA_DIR,
    DATASET_URL,
    MAX_MIDI_FILES,
    MAX_NOTES_PER_FILE,
    PROCESSED_DATA_PATH,
    RAW_MIDI_DIR,
    SEQUENCE_LENGTH,
    VOCAB_PATH,
    ensure_directories,
)

logger = logging.getLogger(__name__)


def list_midi_files(raw_dir: Path = RAW_MIDI_DIR) -> list[Path]:
    """Return sorted list of .mid and .midi files in raw_dir."""
    if not raw_dir.exists():
        return []
    files = [
        p
        for p in raw_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in {".mid", ".midi"}
    ]
    return sorted(files)


def download_maestro_dataset(
    raw_dir: Path = RAW_MIDI_DIR,
    max_files: int = MAX_MIDI_FILES,
    dataset_url: str = DATASET_URL,
    progress_callback: Optional[Callable[[str, float], None]] = None,
) -> list[Path]:
    """Download and extract a subset of the MAESTRO v3.0.0 MIDI dataset.

    Skips downloading if MIDI files already exist in ``raw_dir``.
    """
    ensure_directories()
    raw_dir.mkdir(parents=True, exist_ok=True)

    existing = list_midi_files(raw_dir)
    if existing:
        if progress_callback:
            progress_callback(f"Found {len(existing)} existing MIDI files.", 1.0)
        return existing[:max_files]

    zip_path = DATA_DIR / "maestro-v3.0.0-midi.zip"
    try:
        if progress_callback:
            progress_callback("Downloading MAESTRO v3.0.0 MIDI dataset...", 0.05)

        response = requests.get(dataset_url, stream=True, timeout=120)
        response.raise_for_status()

        total_size = int(response.headers.get("content-length", 0))
        downloaded = 0

        with open(zip_path, "wb") as f:
            for chunk in response.iter_content(chunk_size=1024 * 256):
                if chunk:
                    f.write(chunk)
                    downloaded += len(chunk)
                    if progress_callback and total_size > 0:
                        frac = min(0.7, 0.05 + 0.65 * (downloaded / total_size))
                        progress_callback(
                            f"Downloading dataset ({downloaded // (1024 * 1024)} MB)...",
                            frac,
                        )

        if progress_callback:
            progress_callback("Extracting classical piano MIDI files...", 0.75)

        extracted_paths: list[Path] = []
        with zipfile.ZipFile(zip_path, "r") as zf:
            midi_members = sorted(
                m
                for m in zf.namelist()
                if m.lower().endswith((".mid", ".midi")) and not m.endswith("/")
            )
            if not midi_members:
                raise RuntimeError("Downloaded archive does not contain any MIDI files.")

            selected = midi_members[:max_files]
            for idx, member in enumerate(selected):
                filename = Path(member).name
                target_path = raw_dir / f"{idx:03d}_{filename}"
                with zf.open(member) as src, open(target_path, "wb") as dst:
                    dst.write(src.read())
                extracted_paths.append(target_path)

                if progress_callback:
                    frac = 0.75 + 0.25 * ((idx + 1) / len(selected))
                    progress_callback(
                        f"Extracted {idx + 1}/{len(selected)} MIDI files...",
                        frac,
                    )

        return extracted_paths
    except requests.RequestException as exc:
        raise RuntimeError(f"Failed to download dataset from {dataset_url}: {exc}") from exc
    except zipfile.BadZipFile as exc:
        raise RuntimeError(f"Downloaded dataset archive is corrupted: {exc}") from exc
    finally:
        if zip_path.exists():
            try:
                zip_path.unlink()
            except OSError:
                pass


def quantize_duration(quarter_length: float) -> float:
    """Quantize a note/chord duration to nearest 0.25 quarter-note, clamped to [0.25, 4.0]."""
    try:
        val = float(quarter_length)
    except (TypeError, ValueError):
        return 0.5
    quantized = round(val * 4.0) / 4.0
    return max(0.25, min(4.0, quantized))


def load_midi_file(file_path: Path):
    """Parse a MIDI file with music21, raising clear errors for missing or invalid files."""
    path = Path(file_path)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"MIDI file not found: {path}")
    try:
        return converter.parse(str(path))
    except Exception as exc:
        raise ValueError(f"Invalid or unreadable MIDI file '{path}': {exc}") from exc


def extract_notes_from_midi(
    file_path: Path, max_notes: int = MAX_NOTES_PER_FILE
) -> list[str]:
    """Extract 'pitch|duration' tokens from a single MIDI file.

    Returns an empty list if the MIDI file is invalid or corrupted.
    """
    try:
        score = load_midi_file(file_path)
    except (FileNotFoundError, ValueError) as exc:
        logger.warning("Skipping MIDI file %s: %s", file_path, exc)
        return []

    tokens: list[str] = []
    try:
        elements = score.flatten().notes
    except Exception as exc:
        logger.warning("Failed to flatten notes in %s: %s", file_path, exc)
        return []

    for element in elements:
        dur = quantize_duration(element.quarterLength)
        if isinstance(element, note.Note):
            tokens.append(f"{element.pitch.nameWithOctave}|{dur}")
        elif isinstance(element, chord.Chord):
            pitches = ".".join(p.nameWithOctave for p in element.pitches[:4])
            if pitches:
                tokens.append(f"{pitches}|{dur}")
        if max_notes and len(tokens) >= max_notes:
            break

    return tokens


def prepare_sequences(
    notes: list[str], sequence_length: int = SEQUENCE_LENGTH
) -> tuple[np.ndarray, np.ndarray, dict[str, int], dict[str, str]]:
    """Convert note tokens into integer-encoded (X, y) sequences and vocab mappings."""
    if len(notes) <= sequence_length:
        raise ValueError(
            f"Not enough notes ({len(notes)}) to create sequences of length {sequence_length}."
        )

    vocab = sorted(set(notes))
    token_to_int = {token: idx for idx, token in enumerate(vocab)}
    int_to_token = {str(idx): token for idx, token in enumerate(vocab)}

    encoded = [token_to_int[t] for t in notes]
    x_list = []
    y_list = []
    for i in range(len(encoded) - sequence_length):
        x_list.append(encoded[i : i + sequence_length])
        y_list.append(encoded[i + sequence_length])

    X = np.asarray(x_list, dtype=np.int32)
    y = np.asarray(y_list, dtype=np.int32)
    return X, y, token_to_int, int_to_token


def save_processed_data(
    X: np.ndarray,
    y: np.ndarray,
    token_to_int: dict[str, int],
    int_to_token: dict[str, str],
    data_path: Path = PROCESSED_DATA_PATH,
    vocab_path: Path = VOCAB_PATH,
) -> None:
    """Persist processed sequences and vocabulary mappings to disk."""
    data_path.parent.mkdir(parents=True, exist_ok=True)
    vocab_path.parent.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(data_path, X=X, y=y)
    with open(vocab_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "token_to_int": token_to_int,
                "int_to_token": int_to_token,
            },
            f,
            indent=2,
        )


def load_processed_data(
    data_path: Path = PROCESSED_DATA_PATH,
    vocab_path: Path = VOCAB_PATH,
) -> tuple[np.ndarray, np.ndarray, dict[str, int], dict[str, str]]:
    """Load cached processed sequences and vocabulary mappings from disk."""
    if not data_path.exists():
        raise FileNotFoundError(f"Processed data file not found: {data_path}")
    if not vocab_path.exists():
        raise FileNotFoundError(f"Vocabulary file not found: {vocab_path}")

    with np.load(data_path) as data:
        X = data["X"]
        y = data["y"]

    with open(vocab_path, "r", encoding="utf-8") as f:
        vocab_data = json.load(f)

    return X, y, vocab_data["token_to_int"], vocab_data["int_to_token"]


def preprocess_dataset(
    raw_dir: Path = RAW_MIDI_DIR,
    data_path: Path = PROCESSED_DATA_PATH,
    vocab_path: Path = VOCAB_PATH,
    sequence_length: int = SEQUENCE_LENGTH,
    max_files: int = MAX_MIDI_FILES,
    max_notes_per_file: int = MAX_NOTES_PER_FILE,
    force: bool = False,
    progress_callback: Optional[Callable[[str, float], None]] = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, int], dict[str, str]]:
    """Load cached sequences or parse MIDI files in raw_dir and save processed data."""
    ensure_directories()

    if not force and data_path.exists() and vocab_path.exists():
        if progress_callback:
            progress_callback("Loaded cached preprocessed sequences.", 1.0)
        return load_processed_data(data_path=data_path, vocab_path=vocab_path)

    midi_files = list_midi_files(raw_dir)[:max_files]
    if not midi_files:
        raise FileNotFoundError(
            f"No MIDI files found in '{raw_dir}'. Please download or add MIDI files first."
        )

    all_notes: list[str] = []
    for idx, midi_file in enumerate(midi_files):
        notes = extract_notes_from_midi(midi_file, max_notes=max_notes_per_file)
        all_notes.extend(notes)
        if progress_callback:
            frac = (idx + 1) / len(midi_files)
            progress_callback(
                f"Preprocessed {idx + 1}/{len(midi_files)} MIDI files ({len(all_notes)} tokens)...",
                frac,
            )

    if not all_notes:
        raise ValueError("No valid notes could be extracted from the available MIDI files.")

    X, y, token_to_int, int_to_token = prepare_sequences(
        all_notes, sequence_length=sequence_length
    )
    save_processed_data(
        X,
        y,
        token_to_int,
        int_to_token,
        data_path=data_path,
        vocab_path=vocab_path,
    )
    return X, y, token_to_int, int_to_token
