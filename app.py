"""Streamlit web interface for the AI Music Generator."""

import streamlit as st

from config import (
    DATASET_LICENSE,
    DATASET_NAME,
    DEFAULT_GENERATION_LENGTH,
    DEFAULT_TEMPERATURE,
    EPOCHS,
    MAX_MIDI_FILES,
    MODEL_PATH,
    PROCESSED_DATA_PATH,
    VOCAB_PATH,
    ensure_directories,
)
from data_preparation import download_maestro_dataset, preprocess_dataset
from model import train_model
from music_generator import generate_music

ensure_directories()

st.set_page_config(page_title="AI Music Generator", page_icon="🎹", layout="centered")

st.title("AI Music Generator")
st.write(
    "Generate original classical piano compositions using a stacked LSTM neural "
    f"network trained on MIDI files from **{DATASET_NAME}** ({DATASET_LICENSE})."
)

# Model status banner
model_ready = (
    MODEL_PATH.exists() and PROCESSED_DATA_PATH.exists() and VOCAB_PATH.exists()
)
if model_ready:
    st.success("Trained LSTM model is ready. You can generate music or retrain below.")
else:
    st.info(
        "No trained model found yet. Click **Start Model Training** to download the "
        "dataset, preprocess MIDI sequences, and train the LSTM model."
    )

st.divider()
st.subheader("1. Model Training")

if st.button("Start Model Training", type="primary"):
    progress_bar = st.progress(0.0)
    status_text = st.empty()

    try:
        def on_data_progress(message: str, frac: float) -> None:
            status_text.text(message)
            progress_bar.progress(min(max(frac * 0.3, 0.0), 0.3))

        status_text.text("Checking / downloading classical piano MIDI dataset...")
        download_maestro_dataset(
            max_files=MAX_MIDI_FILES,
            progress_callback=on_data_progress,
        )

        def on_prep_progress(message: str, frac: float) -> None:
            status_text.text(message)
            progress_bar.progress(min(max(0.3 + frac * 0.2, 0.3), 0.5))

        X, y, token_to_int, _ = preprocess_dataset(
            max_files=MAX_MIDI_FILES,
            progress_callback=on_prep_progress,
        )

        def on_epoch_end(epoch: int, total: int, loss: float, acc: float) -> None:
            frac = 0.5 + 0.5 * (epoch / max(total, 1))
            progress_bar.progress(min(max(frac, 0.5), 1.0))
            status_text.text(
                f"Training LSTM: Epoch {epoch}/{total} — Loss: {loss:.4f}, Accuracy: {acc:.4f}"
            )

        status_text.text(
            f"Training LSTM on {len(X)} sequences (vocab size: {len(token_to_int)})..."
        )
        _, history = train_model(
            X,
            y,
            vocab_size=len(token_to_int),
            epochs=EPOCHS,
            epoch_callback=on_epoch_end,
        )
        progress_bar.progress(1.0)
        final_loss = history["loss"][-1] if history.get("loss") else 0.0
        st.success(
            f"Training complete! Final loss: {final_loss:.4f}. Model saved to `{MODEL_PATH.name}`."
        )
    except Exception as exc:
        st.error(f"Training failed: {exc}")

st.divider()
st.subheader("2. Generate Music")

generation_length = st.slider(
    "Generation Length (number of notes/chords)",
    min_value=50,
    max_value=500,
    value=DEFAULT_GENERATION_LENGTH,
    step=25,
)

if st.button("Generate Music"):
    if not (MODEL_PATH.exists() and PROCESSED_DATA_PATH.exists() and VOCAB_PATH.exists()):
        st.error(
            "Trained model or processed dataset is missing. Please run **Start Model Training** first."
        )
    else:
        try:
            with st.spinner("Generating classical piano composition..."):
                midi_path, tokens = generate_music(
                    num_notes=generation_length,
                    temperature=DEFAULT_TEMPERATURE,
                )
            st.session_state["last_midi_path"] = str(midi_path)
            st.session_state["last_token_count"] = len(tokens)
            st.success(
                f"Generated {len(tokens)} notes/chords and saved `{midi_path.name}`."
            )
        except Exception as exc:
            st.error(f"Music generation failed: {exc}")

last_midi = st.session_state.get("last_midi_path")
if last_midi:
    from pathlib import Path

    midi_file = Path(last_midi)
    if midi_file.exists():
        with open(midi_file, "rb") as f:
            st.download_button(
                label="Download Generated MIDI",
                data=f.read(),
                file_name=midi_file.name,
                mime="audio/midi",
            )
