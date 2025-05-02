"""visionapp: A Flower / TensorFlow app for day/night camera trap images."""

import os
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import model_from_json
from flwr_datasets.partitioner import IidPartitioner
from datasets import load_dataset
from tensorflow.keras.mixed_precision import set_global_policy
import cv2
import numpy as np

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
    with open("./models/model-mobilenetv3.json", "r") as json_file:
        json_model = json_file.read()
    model = model_from_json(json_model)  # Reconstruct model
    model.load_weights("./models/model-mobilenetv3.h5")  # Load weights
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model

def preprocess_camera_trap_image(images, labels):
    """Process a batch of images with OpenCV-based enhancements."""
    
    def _process_single_image(image_np):
        img_np = image_np.numpy().astype(np.uint8)
        img_np = cv2.resize(img_np, (224, 224))

        try:
            lab = cv2.cvtColor(img_np, cv2.COLOR_RGB2LAB)
            l, a, b = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            cl = clahe.apply(l)
            updated_lab = cv2.merge((cl, a, b))
            img_np = cv2.cvtColor(updated_lab, cv2.COLOR_LAB2RGB)
        except Exception:
            pass

        try:
            img_np = cv2.fastNlMeansDenoisingColored(img_np, None, 10, 10, 7, 21)
        except Exception:
            pass

        img_np = img_np.astype(np.float32)
        img_np = tf.keras.applications.mobilenet_v3.preprocess_input(img_np)
        return img_np

    # Map function to process each image in the batch individually
    processed_images = tf.map_fn(
        lambda x: tf.py_function(_process_single_image, [x], tf.float32),
        images,
        fn_output_signature=tf.TensorSpec(shape=(224, 224, 3), dtype=tf.float32)
    )
    
    # Ensure the batch dimension is preserved and shapes are explicitly set
    processed_images.set_shape([None, 224, 224, 3])
    
    # Ensure labels are properly cast
    labels = tf.cast(labels, tf.int32)
    
    return processed_images, labels


# TF function wrapper for performance
@tf.function
def preprocess_tf_wrapper(images, labels):
    """TensorFlow function wrapper for the preprocessing function."""
    # For simpler operations that don't need numpy conversion
    images = tf.image.resize(images, (224, 224))
    images = tf.cast(images, tf.float32)
    
    # Apply standardized preprocessing for MobileNetV3
    images = tf.keras.applications.mobilenet_v3.preprocess_input(images)
    
    # Ensure label is int32
    labels = tf.cast(labels, tf.int32)
    
    return images, labels

# Load the federated dataset once, globally
fds = load_dataset("imagefolder", data_dir="/workspace/axolotl/flowerproject/vision_final")

def load_data(partition_id, num_partitions):
    """Load partitioned dataset for federated learning with enhanced preprocessing."""
    global fds

    train_dataset = fds["train"]

    # Apply partitioning
    partitioner = IidPartitioner(num_partitions=num_partitions)
    partitioner.dataset = train_dataset

    # Load the correct partition
    partition = partitioner.load_partition(partition_id)
    partition.set_format("numpy")

    # Split 80-20 train-test
    partition_split = partition.train_test_split(test_size=0.25)
    
    # Create TF datasets with the updated batch size
    train_ds = partition_split["train"].to_tf_dataset(
        columns="image", label_cols="label", batch_size=64,  # Optimal batch size for MobileNetV3
        shuffle=True
    )
    test_ds = partition_split["test"].to_tf_dataset(
        columns="image", label_cols="label", batch_size=64,
        shuffle=True
    )

    # Choose which preprocessing function to use
    # Option 1: Use the full OpenCV-based preprocessing (may be slower but better for day/night)
    train_ds = train_ds.map(preprocess_camera_trap_image, num_parallel_calls=tf.data.AUTOTUNE)
    
    # Option 2: Use the TF-optimized preprocessing (faster but less specialized)
    # train_ds = train_ds.map(preprocess_tf_wrapper, num_parallel_calls=tf.data.AUTOTUNE)
    
    # Cache and prefetch for better performance
    train_ds = train_ds.cache().prefetch(buffer_size=tf.data.AUTOTUNE)
    
    # Apply the same preprocessing to test data
    test_ds = test_ds.map(preprocess_camera_trap_image, num_parallel_calls=tf.data.AUTOTUNE)
    # test_ds = test_ds.map(preprocess_tf_wrapper, num_parallel_calls=tf.data.AUTOTUNE)
    test_ds = test_ds.cache().prefetch(buffer_size=tf.data.AUTOTUNE)

    return train_ds, test_ds