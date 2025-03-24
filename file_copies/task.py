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
from tensorflow.keras.metrics import Precision, Recall

# Reduce TensorFlow logging verbosity
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"


def load_model():
    """Load and compile a pre-trained model."""
    with open("model-bwab.json", "r") as json_file:
        json_model = json_file.read()
    
    model = model_from_json(json_model)  # Reconstruct model
    model.load_weights("model-bwab.weights.h5")  # Load weights
    
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])
    return model


# # Your preprocessing function
# def wav_to_spectrogram(y, label, sr=16000):
#     # Pad or truncate to 5 seconds
#     y = y["array"] if isinstance(y, dict) else y  # Extract array if needed
#     target_length = int(5 * sr)
#     if len(y) < target_length:
#         y = np.pad(y, (0, target_length - len(y)))
#     else:
#         y = y[:target_length]
    
#     # Compute the spectrogram
#     S = librosa.stft(y, n_fft=800)
#     S_db = librosa.amplitude_to_db(np.abs(S), ref=np.max)
#     S_db = np.reshape(cv2.resize(S_db, (224, 224)), newshape=(224, 224, 1))
    
#     return S_db,label

# def wav_to_spectrogram_tf(y, label):
#     spectrogram, label = tf.py_function(
#         func=wav_to_spectrogram,
#         inp=[y, label],
#         Tout=[tf.float32, tf.int32]  # Adjust `tf.int32` if labels are different
#     )
#     spectrogram.set_shape((224, 224, 1))  # Set explicit shape for TF graph compatibility
#     return spectrogram, label

# # Function to process each example in the dataset
# def process_example(example):
#     audio_array = example['audio']['array']
#     # Apply the transformation
#     spectrogram = wav_to_spectrogram(audio_array)
#     # Replace the audio array with the spectrogram
#     example['audio']['array'] = spectrogram
#     return example 

def wav_to_spectrogram(sample):
    y = sample["audio"]["array"]  # Extract audio array
    sr = sample["audio"]["sampling_rate"]  # Extract sampling rate

    # Pad or truncate to 5 seconds
    target_length = int(5 * sr)
    if len(y) < target_length:
        y = np.pad(y, (0, target_length - len(y)))
    else:
        y = y[:target_length]

    # Compute spectrogram
    S = librosa.stft(y, n_fft=800)
    S_db = librosa.amplitude_to_db(np.abs(S), ref=np.max)
    S_db = np.reshape(cv2.resize(S_db, (224, 224)), newshape=(224, 224, 1))
    
    return {"audio": S_db, "label": sample["label"]}  # Replace audio with spectrogram

# Load dataset only once
fds = load_dataset("audiofolder", data_dir="/workspace/axolotl/flowerproject/audio_dataset")
fds = fds.map(wav_to_spectrogram)

#here apply function to fds and preprocess just once globally and then use for entire simulation

def load_and_preprocess_image(image, label):
    """Preprocess an image for training with MobileNetV3."""
    #image = tf.image.resize(image, (224, 224))  # Resize to match MobileNetV3
    image = tf.cast(image, tf.float32)  # Ensure correct dtype
    image = tf.keras.applications.mobilenet_v3.preprocess_input(image)  # Normalize
    
    label = tf.cast(label, tf.int32)  # Ensure label is int32
    return image, label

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
    
    partition1.set_format(type="numpy", columns=["audio","label"])
    partition2.set_format(type="numpy", columns=["audio","label"])

    # print(partition1[0])  # Check the first sample
    # print(type(partition1[0]["audio"]))  # Should be <class 'numpy.ndarray'>


    train_ds = partition1.to_tf_dataset(
        columns="audio", label_cols="label", batch_size=32, shuffle=True
    )
    test_ds = partition2.to_tf_dataset(
        columns="audio", label_cols="label", batch_size=32, shuffle=True
    )
    # print(train_ds)
    # print(type(train_ds))

    
    
    # train_ds = train_ds.map(load_and_preprocess_image, num_parallel_calls=tf.data.AUTOTUNE)
    # test_ds = test_ds.map(load_and_preprocess_image, num_parallel_calls=tf.data.AUTOTUNE)

    
    return train_ds, test_ds

