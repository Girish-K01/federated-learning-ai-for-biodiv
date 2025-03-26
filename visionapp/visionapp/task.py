"""visionapp: A Flower / TensorFlow app."""

import os
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import model_from_json
from flwr_datasets.partitioner import IidPartitioner
from datasets import load_dataset
from tensorflow.keras.mixed_precision import set_global_policy

# Enable mixed precision
set_global_policy('mixed_float16')

# Enable XLA (JIT compilation for TensorFlow optimizations)
tf.config.optimizer.set_jit(True)  

# Configure GPU memory growth
gpus = tf.config.experimental.list_physical_devices("GPU")
for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu, True)

# Reduce TensorFlow logging verbosity
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

def load_model():
    """Load and compile a pre-trained model with MirroredStrategy."""
    strategy = tf.distribute.MirroredStrategy()
    # print(f"Number of devices: {strategy.num_replicas_in_sync}")

    with strategy.scope():
        with open("model-bwvbl.json", "r") as json_file:
            json_model = json_file.read()
        model = model_from_json(json_model)  # Reconstruct model
        model.load_weights("model-bwvbl.weights.h5")  # Load weights
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"]
        )
    return model

def load_and_preprocess_image(image, label):
    """Preprocess an image for training with MobileNetV3."""
    image = tf.image.resize(image, (224, 224))  # Resize to match MobileNetV3
    image = tf.cast(image, tf.float32)           # Ensure correct dtype
    image = tf.keras.applications.mobilenet_v3.preprocess_input(image)  # Normalize
    label = tf.cast(label, tf.int32)             # Ensure label is int32
    return image, label

# Load the federated dataset once, globally
fds = load_dataset("imagefolder", data_dir="/workspace/axolotl/flowerproject/dataset_flower_final")

def load_data(partition_id, num_partitions):
    """Load partitioned dataset for federated learning."""
    global fds

    train_dataset = fds["train"]

    # Apply partitioning
    partitioner = IidPartitioner(num_partitions=num_partitions)
    partitioner.dataset = train_dataset

    # Load the correct partition
    partition = partitioner.load_partition(partition_id)

    # Split 80-20 train-test
    partition_split = partition.train_test_split(test_size=0.3, stratify_by_column="label") #change to 0.3 and see
    
    # Create TF datasets with the updated batch size (64) and enable caching and prefetching
    train_ds = partition_split["train"].to_tf_dataset(
        columns="image", label_cols="label", batch_size=64, shuffle=True
    )
    test_ds = partition_split["test"].to_tf_dataset(
        columns="image", label_cols="label", batch_size=64, shuffle=True
    )

    # Map the preprocessing function, then cache and prefetch for better performance
    train_ds = train_ds.map(load_and_preprocess_image, num_parallel_calls=tf.data.AUTOTUNE)
    train_ds = train_ds.cache().prefetch(buffer_size=tf.data.AUTOTUNE)

    test_ds = test_ds.map(load_and_preprocess_image, num_parallel_calls=tf.data.AUTOTUNE)
    test_ds = test_ds.cache().prefetch(buffer_size=tf.data.AUTOTUNE)

    return train_ds, test_ds
