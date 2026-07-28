import librosa
import numpy as np
import tensorflow as tf

SAMPLE_RATE = 22050
DURATION = 4
N_MELS = 128
TARGET_SIZE = (96, 96)

def audio_to_melspectrogram(file_path, sr=SAMPLE_RATE, duration=DURATION, n_mels=N_MELS):
    """Convert a single audio file to a mel-spectrogram in dB scale."""
    y, sr = librosa.load(file_path, sr=sr, duration=duration)

    target_len = sr * duration
    if len(y) < target_len:
        y = np.pad(y, (0, target_len - len(y)))

    mel_spec = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=n_mels)
    mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)

    return mel_spec_db

def prepare_for_model(mel_spec_db, target_size=TARGET_SIZE):
    """Take a single (n_mels, time_frames) spectrogram and prepare it 
    for MobileNetV2: add channel dim, repeat to 3 channels, resize, preprocess."""

    # Step 1: add a channel dim to the SINGLE spectrogram (not the batch X)
    # mel_spec_db shape: (128, 173) -> (128, 173, 1)
    reshaped = mel_spec_db[..., np.newaxis]

    # Step 2: repeat that single channel into 3 (R=G=B)
    # (128, 173, 1) -> (128, 173, 3)
    rgb = np.repeat(reshaped, 3, axis=-1)

    # Step 3: resize to MobileNetV2's expected input size
    resized = tf.image.resize(rgb, target_size).numpy()  # (96, 96, 3)

    # Step 4: MobileNetV2's own preprocessing function
    preprocessed = tf.keras.applications.mobilenet_v2.preprocess_input(resized)

    # Step 5: add a batch dimension - Keras always expects (batch, H, W, C)
    # (96, 96, 3) -> (1, 96, 96, 3)
    return np.expand_dims(preprocessed, axis=0)

def preprocess_single_file(file_path):
    """Full pipeline: file path -> model-ready array, for a SINGLE prediction."""
    mel_spec_db = audio_to_melspectrogram(file_path)
    return prepare_for_model(mel_spec_db)

