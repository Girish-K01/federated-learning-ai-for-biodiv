"""visionapp: A Flower / TensorFlow app."""

import os
import librosa
import numpy as np
import tensorflow as tf
import cv2
from tensorflow import keras
from tensorflow.keras.models import model_from_json
from flwr_datasets import FederatedDataset
from flwr_datasets.partitioner import IidPartitioner
from datasets import load_dataset

# Reduce TensorFlow logging verbosity
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"


def load_model():
    """Load and compile a pre-trained model."""
    with open("model-bwab.json", "r") as json_file:
        json_model = json_file.read()
    
    model = model_from_json(json_model)  # Reconstruct model
    model.load_weights("model-bwab.weights.h5")  # Load weights
    
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    return model


def wav_to_spectrogram(y, sr=16000):
    """Convert raw waveform to spectrogram."""
    
    # Ensure y is a NumPy array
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



# Load dataset only once
fds = load_dataset("audiofolder", data_dir="/workspace/axolotl/flowerproject/audio_dataset")

fds = fds.map(preprocess_audio, batched=True)


#here apply function to fds and preprocess just once globally and then use for entire simulation

def load_data(partition_id, num_partitions):
    """Load partitioned dataset for federated learning."""
    global fds
    
    train_dataset = fds["train"]
    test_dataset = fds["test"]

    # Apply partitioning
    partitioner1 = IidPartitioner(num_partitions=num_partitions)
    partitioner2 = IidPartitioner(num_partitions=num_partitions)
    partitioner1.dataset = train_dataset
    partitioner2.dataset = test_dataset

    # Load the correct partition
    partition1 = partitioner1.load_partition(partition_id)
    partition2 = partitioner2.load_partition(partition_id)
    
    partition1.set_format("numpy")
    partition2.set_format("numpy")

    train_ds = partition1.to_tf_dataset(
        columns="audio", label_cols="label", batch_size=32, shuffle=True
    )
    test_ds = partition2.to_tf_dataset(
        columns="audio", label_cols="label", batch_size=32, shuffle=True
    )

    return train_ds, test_ds

