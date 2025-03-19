import os
import numpy as np
import tensorflow as tf
import librosa
import cv2
from tensorflow.keras.models import model_from_json
from datasets import load_dataset
from tensorflow.keras.optimizers import Adam

# Reduce TensorFlow logging verbosity
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

# === Load Model ===
def load_model():
    """Load and compile a pre-trained model."""
    with open("model-bwab.json", "r") as json_file:
        json_model = json_file.read()
    
    model = model_from_json(json_model)  # Reconstruct model
    model.load_weights("model-bwab.weights.h5")  # Load weights
    
    model.compile(optimizer=Adam(learning_rate=1e-3),
                  loss='sparse_categorical_crossentropy',
                  metrics=["accuracy"])
    return model


# === Preprocessing Function ===
def wav_to_spectrogram(y, sr=16000):
    """Convert raw waveform to spectrogram."""
    y = np.asarray(y, dtype=np.float32)

    # Pad or truncate to 5 seconds
    target_length = int(5 * sr)
    if len(y) < target_length:
        y = np.pad(y, (0, target_length - len(y)))
    else:
        y = y[:target_length]

    # Compute the spectrogram
    S = librosa.stft(y, n_fft=800)
    S_db = librosa.amplitude_to_db(np.abs(S), ref=np.max)

    # Resize to (224, 224)
    S_db = cv2.resize(S_db, (224, 224), interpolation=cv2.INTER_LINEAR)

    # Ensure correct shape (224, 224, 1)
    S_db = np.expand_dims(S_db, axis=-1)
    
    return S_db


def preprocess_audio(batch):
    batch["audio"] = np.asarray([wav_to_spectrogram(audio["array"]) for audio in batch["audio"]])
    return batch


# === Load Dataset ===
print("Loading dataset...")
fds = load_dataset("audiofolder", data_dir="/workspace/axolotl/flowerproject/audio_dataset")

print("Preprocessing dataset...")
fds = fds.map(preprocess_audio, batched=True)

# === Convert to TensorFlow Dataset ===
train_ds = fds["train"].to_tf_dataset(columns="audio", label_cols="label", batch_size=32, shuffle=True)
test_ds = fds["test"].to_tf_dataset(columns="audio", label_cols="label", batch_size=32, shuffle=True)

# === Load Model ===
print("Loading model...")
model = load_model()

# === Train the Model ===
print("Starting training...")
model.fit(train_ds, epochs=5, verbose=1)

# === Evaluate Model ===
print("Evaluating model...")
loss, accuracy = model.evaluate(test_ds)
print(f"Test Accuracy: {accuracy:.4f}")
