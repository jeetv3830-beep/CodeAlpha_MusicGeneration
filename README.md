# AI Music Generation using LSTM

An AI-powered classical piano music generation application built with Python, TensorFlow/Keras, `music21`, and Streamlit for **CodeAlpha AI Internship – Task 3**. The system learns melodic and rhythmic patterns from classical piano MIDI performances using a stacked LSTM neural network and generates original, playable MIDI compositions.

## Features

- **Automated Dataset Acquisition**: Downloads and extracts a configurable subset of the **MAESTRO v3.0.0 (MIDI-only)** classical piano dataset into `data/raw/`.
- **MIDI Preprocessing with `music21`**: Extracts notes, chords, and quantized durations (`pitch|duration`), builds integer-encoded training sequences, and caches processed arrays (`data/processed_sequences.npz`) and vocabulary mappings (`models/vocab.json`).
- **Stacked LSTM Neural Network**: Uses an `Embedding` + 2-layer `LSTM` + `Dropout` + `Dense (softmax)` architecture tuned to train smoothly on a standard laptop CPU.
- **Temperature-Controlled Generation**: Autoregressively samples new note/chord sequences with temperature scaling and exports valid `.mid` files to `outputs/`.
- **Streamlit Web Interface**: Simple **AI Music Generator** UI to train the model, monitor progress, select generation length, generate music, and download MIDI files.

## Technologies Used

- Python 3.12+
- TensorFlow / Keras
- `music21`
- `pretty_midi`
- NumPy
- Streamlit
- Requests
- Pytest

## Project Structure

```text
CodeAlpha_MusicGeneration/
├── app.py                  # Streamlit web application ("AI Music Generator")
├── config.py               # Central configuration and hyperparameters
├── data_preparation.py     # Dataset download and music21 MIDI preprocessing
├── model.py                # LSTM model definition, training, and persistence
├── music_generator.py      # Sequence generation and MIDI file export
├── requirements.txt        # Python dependencies
├── README.md               # Project documentation
├── .gitignore              # Git ignore rules
├── .env.example            # Optional environment variable overrides
├── data/                   # Downloaded MIDI files and cached sequences (gitignored)
├── models/                 # Saved Keras model and vocabulary (gitignored)
├── outputs/                # Generated MIDI compositions (gitignored)
└── tests/                  # Automated pytest suite
    ├── test_data_preparation.py
    ├── test_model.py
    └── test_music_generator.py
```

## Installation (Windows)

1. Clone the repository and open a terminal inside `CodeAlpha_MusicGeneration`:
   ```powershell
   git clone https://github.com/<your-username>/CodeAlpha_MusicGeneration.git
   cd CodeAlpha_MusicGeneration
   ```

2. Create and activate a virtual environment (Python 3.12 recommended for TensorFlow on Windows):
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

3. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```

4. *(Optional)* Copy `.env.example` to `.env` if you want to customize `MAX_MIDI_FILES`, `EPOCHS`, or `SEQUENCE_LENGTH`.

## Dataset Attribution & Download

- **Dataset**: [MAESTRO v3.0.0 (MIDI-only)](https://magenta.tensorflow.org/datasets/maestro) by Google Magenta
- **License**: Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (**CC BY-NC-SA 4.0**)
- **Note**: Dataset files are not committed to this repository. They are downloaded automatically when you run training from the UI or via Python:

```powershell
python -c "from data_preparation import download_maestro_dataset, preprocess_dataset; download_maestro_dataset(); preprocess_dataset()"
```

## Training the Model

You can train the model directly from the Streamlit interface by clicking **Start Model Training**, or from the command line:

```powershell
python -c "from data_preparation import download_maestro_dataset, preprocess_dataset; from model import train_model; download_maestro_dataset(); X, y, t2i, _ = preprocess_dataset(); train_model(X, y, vocab_size=len(t2i))"
```

Trained weights are saved to `models/lstm_music_model.keras` so the app does not retrain on startup.

## Launching the Streamlit Application

```powershell
streamlit run app.py
```

1. Open the local URL shown in the terminal (typically `http://localhost:8501`).
2. Click **Start Model Training** if no trained model exists yet.
3. Choose the **Generation Length** slider value.
4. Click **Generate Music**, then click **Download Generated MIDI** to save the `.mid` file.
5. Open the `.mid` file in any standard MIDI player (e.g., Windows Media Player, VLC with SoundFont, MuseScore, or a DAW).

## Running Tests

Run the automated test suite with `pytest`:

```powershell
pytest -v
```
