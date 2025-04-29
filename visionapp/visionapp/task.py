"""firstapp: A Flower / TensorFlow app."""

import os
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import model_from_json
from flwr_datasets.partitioner import IidPartitioner
from datasets import load_dataset
#from tensorflow.keras.mixed_precision import set_global_policy
import cv2
import numpy as np

# Enable mixed precision
#set_global_policy('mixed_float16')

# Enable XLA (JIT compilation for TensorFlow optimizations)
tf.config.optimizer.set_jit(True)  

# Configure GPU memory growth
gpus = tf.config.experimental.list_physical_devices("GPU")
for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu, True)

# Reduce TensorFlow logging verbosity
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

def load_model():
    with open("./models/model-mobilenetv3small075.json", "r") as json_file:
        json_model = json_file.read()
    model = model_from_json(json_model)
    model.load_weights("./models/model-mobilenetv3small075.h5")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model

# Create a gamma lookup table once
gamma = 1.3
GAMMA_LUT = np.array([((i/255.0)**(1.0/gamma))*255 for i in np.arange(0,256)]).astype("uint8")

def lab_clahe_gamma(image_np):
    global GAMMA_LUT
    """Apply LAB color space CLAHE and gamma correction for image enhancement."""
    # Convert from [0, 255] if needed
    if image_np.max() <= 1.0:
        image_np = (image_np * 255).astype(np.uint8)
    else:
        image_np = image_np.astype(np.uint8)

    # Convert RGB -> LAB
    lab = cv2.cvtColor(image_np, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)

    # Apply CLAHE on L-channel
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    l = clahe.apply(l)

    lab = cv2.merge((l, a, b))
    image_np = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)

    # Apply Gamma correction using pre-computed LUT
    image_np = cv2.LUT(image_np, GAMMA_LUT)

    # Normalize to [0,1]
    image_np = image_np.astype(np.float32) / 255.0
    return image_np

IMAGENET_MEAN = tf.constant([0.485, 0.456, 0.406], dtype=tf.float32)
IMAGENET_STD  = tf.constant([0.229, 0.224, 0.225], dtype=tf.float32)

def load_and_preprocess_image(image, label):
    global IMAGENET_MEAN
    global IMAGENET_STD
    """Preprocess an image for training with MobileNetV3."""
    image = tf.image.resize(image, (224, 224))  # Resize to match MobileNetV3
    
    # Convert Tensor to numpy, apply OpenCV, then back to Tensor
    image = tf.numpy_function(lab_clahe_gamma, [image], tf.float32)
    image.set_shape([224, 224, 3])  # Important for TF static shape tracing
    
    # # Standard normalization (ImageNet stats)
    # mean = tf.constant([0.485, 0.456, 0.406], dtype=tf.float32)
    # std = tf.constant([0.229, 0.224, 0.225], dtype=tf.float32)
    image = (image - IMAGENET_MEAN) / IMAGENET_STD
    
    label = tf.cast(label, tf.int32)
    return image, label


# Load the federated dataset once, globally
fds = load_dataset("imagefolder", data_dir="/workspace/axolotl/flowerproject/vision_final")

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
    partition_split = partition.train_test_split(test_size=0.25)
    
    # First apply the preprocessing function to individual examples
    train_ds = partition_split["train"].to_tf_dataset(
        columns="image", label_cols="label", 
        shuffle=True
    )
    test_ds = partition_split["test"].to_tf_dataset(
        columns="image", label_cols="label",
        shuffle=True
    )

    # Map the preprocessing function
    train_ds = train_ds.map(load_and_preprocess_image, num_parallel_calls=tf.data.AUTOTUNE)
    test_ds = test_ds.map(load_and_preprocess_image, num_parallel_calls=tf.data.AUTOTUNE)
    
    # Now batch the data after preprocessing
    train_ds = train_ds.batch(64).cache().prefetch(buffer_size=tf.data.AUTOTUNE)
    test_ds = test_ds.batch(64).cache().prefetch(buffer_size=tf.data.AUTOTUNE)

    return train_ds, test_ds
