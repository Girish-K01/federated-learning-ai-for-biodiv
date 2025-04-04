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

def create_day_night_aware_model(num_classes=82):
    """Create a camera trap optimized model with day/night awareness."""
    # Base feature extractor
    base_model = tf.keras.applications.MobileNetV3Small(
        input_shape=(224, 224, 3),
        include_top=False,
        weights="imagenet"
    )
    
    # Unfreeze the top layers for fine-tuning
    for layer in base_model.layers[-30:]:
        layer.trainable = True
    
    # Main input for the image
    inputs = tf.keras.Input(shape=(224, 224, 3))
    
    # Pass through base model
    x = base_model(inputs)
    
    # Add Squeeze-and-Excitation block
    se_ratio = 0.25
    channels = tf.keras.backend.int_shape(x)[-1]
    
    # Squeeze (global average pooling)
    se = tf.keras.layers.GlobalAveragePooling2D()(x)
    se = tf.keras.layers.Reshape((1, 1, channels))(se)
    
    # Excitation (two FC layers with bottleneck)
    se = tf.keras.layers.Conv2D(
        filters=max(1, int(channels * se_ratio)),
        kernel_size=1,
        activation='swish'
    )(se)
    se = tf.keras.layers.Conv2D(
        filters=channels,
        kernel_size=1,
        activation='sigmoid'
    )(se)
    
    # Scale the input features
    x = tf.keras.layers.Multiply()([x, se])
    
    # Continue with spatial pooling
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    
    # Add dropout for regularization
    x = tf.keras.layers.Dropout(0.5)(x)
    
    # Final classification layer
    outputs = tf.keras.layers.Dense(num_classes, activation='softmax')(x)
    
    # Create model
    model = tf.keras.Model(inputs=inputs, outputs=outputs)
    
    # Compile with learning rate scheduler
    lr_schedule = tf.keras.optimizers.schedules.ExponentialDecay(
        initial_learning_rate=0.001,
        decay_steps=500,
        decay_rate=0.95,
        staircase=True
    )
    
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr_schedule),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model

def apply_clahe(image):
    """Apply CLAHE to enhance contrast especially in night images."""
    # Convert to LAB color space
    if tf.shape(image)[-1] == 3:  # Only for RGB images
        # Make sure image is in range [0,1]
        image = tf.clip_by_value(image, 0.0, 1.0)
        
        # Convert to uint8 for CLAHE
        image_uint8 = tf.cast(image * 255.0, tf.uint8)
        
        # Convert to YUV color space using uint8 input
        try:
            image_yuv = tf.image.rgb_to_yuv(image_uint8)
        except TypeError:
            # Alternative approach if the above fails
            # First convert back to float32 in [0,1] range as tf.image.rgb_to_yuv may expect this format
            image_float = tf.cast(image_uint8, tf.float32) / 255.0
            image_yuv = tf.image.rgb_to_yuv(image_float)
            image_yuv = tf.cast(image_yuv * 255.0, tf.uint8)  # Convert back to uint8
            
        # Extract luminance channel
        y_channel = image_yuv[..., 0:1]
        
        # Apply histogram equalization to Y channel
        y_float = tf.cast(y_channel, tf.float32) / 255.0
        y_equalized = tf.image.per_image_standardization(y_float)
        y_equalized = tf.clip_by_value(y_equalized, -1.0, 1.0)  # Clip values
        y_equalized = (y_equalized + 1.0) / 2.0 * 255.0  # Rescale to [0,255]
        y_equalized = tf.cast(y_equalized, tf.uint8)
        
        # Combine with original UV channels
        result = tf.concat([
            tf.cast(y_equalized, tf.float32) / 255.0, 
            tf.cast(image_yuv[..., 1:], tf.float32) / 255.0
        ], axis=-1)
        
        # Convert back to RGB
        result = tf.image.yuv_to_rgb(result)
        return tf.clip_by_value(result, 0.0, 1.0)  # Ensure output is in [0,1]
    
    return image

def bilateral_filter_tf(image):
    """Simplified bilateral filter implementation compatible with older TF versions."""
    # Use standard Gaussian blur as a fallback
    # Create a simple Gaussian blur using depthwise convolution
    kernel_size = 5
    sigma = 1.5
    
    # Create a 2D Gaussian kernel
    x = tf.range(-kernel_size // 2 + 1, kernel_size // 2 + 1, dtype=tf.float32)
    x, y = tf.meshgrid(x, x)
    kernel = tf.exp(-(x**2 + y**2) / (2 * sigma**2))
    kernel = kernel / tf.reduce_sum(kernel)
    
    # Reshape kernel for depthwise convolution
    kernel = tf.reshape(kernel, [kernel_size, kernel_size, 1, 1])
    kernel = tf.tile(kernel, [1, 1, 3, 1])  # Repeat for each channel
    
    # Expand dimensions for convolution
    image_expanded = tf.expand_dims(image, axis=0)
    
    # Apply convolution
    blurred = tf.nn.depthwise_conv2d(
        image_expanded, kernel, strides=[1, 1, 1, 1], padding='SAME')
    blurred = tf.squeeze(blurred, axis=0)
    
    # Simple edge-aware blending
    edges = tf.abs(image - blurred)
    edge_weight = tf.exp(-tf.reduce_sum(edges, axis=-1, keepdims=True) * 10)
    filtered = image * edge_weight + blurred * (1 - edge_weight)
    
    return filtered

def load_and_preprocess_image(image, label):
    """Enhanced preprocessing pipeline for day/night camera trap images."""
    image = tf.image.resize(image, (224, 224))
    image = tf.cast(image, tf.float32) / 255.0  # Normalize to 0-1
    
    # Apply CLAHE-like enhancement
    image = apply_clahe(image)
    
    # Apply bilateral filter to reduce noise while preserving edges
    image = bilateral_filter_tf(image)
    
    # Standard MobileNetV3 preprocessing
    image = image * 2.0 - 1.0  # Scale to [-1, 1]
    
    label = tf.cast(label, tf.int32)
    return image, label

fds = load_dataset("imagefolder", data_dir="/workspace/axolotl/flowerproject/vision_final")

def load_data(partition_id, num_partitions):
    """Load partitioned dataset with enhanced preprocessing for camera traps."""
    global fds

    train_dataset = fds["train"]

    # Apply partitioning - consider using non-IID partitioner for ecological data
    partitioner = IidPartitioner(num_partitions=num_partitions)
    partitioner.dataset = train_dataset

    # Load the correct partition
    partition = partitioner.load_partition(partition_id)

    # Split 80-20 train-test
    partition_split = partition.train_test_split(test_size=0.25)
    
    # Create TF datasets with adjusted batch size
    train_ds = partition_split["train"].to_tf_dataset(
        columns="image", label_cols="label", batch_size=32, shuffle=True
    )
    test_ds = partition_split["test"].to_tf_dataset(
        columns="image", label_cols="label", batch_size=32, shuffle=False
    )

    # Apply enhanced preprocessing
    train_ds = train_ds.map(load_and_preprocess_image, num_parallel_calls=tf.data.AUTOTUNE)
    
    # Add data augmentation for training only
    train_ds = train_ds.map(
        lambda x, y: (tf.cond(
            tf.random.uniform([], 0, 1) > 0.5,
            lambda: tf.image.random_brightness(x, 0.2),
            lambda: x
        ), y),
        num_parallel_calls=tf.data.AUTOTUNE
    )
    
    train_ds = train_ds.cache().prefetch(buffer_size=tf.data.AUTOTUNE)
    test_ds = test_ds.map(load_and_preprocess_image, num_parallel_calls=tf.data.AUTOTUNE)
    test_ds = test_ds.cache().prefetch(buffer_size=tf.data.AUTOTUNE)

    return train_ds, test_ds

def load_model():
    """Load or create a camera trap optimized model."""
    try:
        with open("./models/model-camtrapv.json", "r") as json_file:
            json_model = json_file.read()
        model = model_from_json(json_model)
        model.load_weights("./models/model-camtrapv.h5")
        
        # Recompile with updated learning rate schedule
        lr_schedule = tf.keras.optimizers.schedules.ExponentialDecay(
            initial_learning_rate=0.001,
            decay_steps=500,
            decay_rate=0.95,
            staircase=True
        )
        
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=lr_schedule),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"]
        )
    except (FileNotFoundError, ValueError):
        # Create model if loading fails
        model = create_day_night_aware_model()
        
    return model