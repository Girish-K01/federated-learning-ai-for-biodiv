"""visionapp: A Flower / TensorFlow app."""

import os
import logging
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import model_from_json
from flwr_datasets.partitioner import IidPartitioner
from datasets import load_dataset, Features, Array2D, Value

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def load_model():
    """Load and compile a pre-trained model with MirroredStrategy."""
    try:
        strategy = tf.distribute.MirroredStrategy()
        logger.info("Using MirroredStrategy for model loading")

        with strategy.scope():
            # Attempt to load model configuration
            model_config_path = "./models/model-bwabs.json"
            weights_path = "./models/model-bwabs.weights.h5"

            if not os.path.exists(model_config_path):
                logger.error(f"Model configuration not found: {model_config_path}")
                raise FileNotFoundError(f"Model configuration not found at {model_config_path}")

            if not os.path.exists(weights_path):
                logger.error(f"Model weights not found: {weights_path}")
                raise FileNotFoundError(f"Model weights not found at {weights_path}")

            # Load model configuration
            with open(model_config_path, "r") as json_file:
                json_model = json_file.read()
            
            # Reconstruct and load weights
            model = model_from_json(json_model)
            model.load_weights(weights_path)
            
            # Compile with default optimizer
            model.compile(
                optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
                loss="sparse_categorical_crossentropy",
                metrics=["accuracy"]
            )
            
            logger.info("Model loaded and compiled successfully")
            return model

    except Exception as e:
        logger.error(f"Error loading model: {e}")
        raise

def load_and_preprocess_spectrogram(spectrogram, label):
    """Preprocess a spectrogram for training with robust error handling."""
    try:
        # Expand dimensions and ensure correct shape
        spectrogram = tf.expand_dims(spectrogram, axis=-1)  # Add channel dimension
        
        # Resize to consistent shape
        spectrogram = tf.image.resize(spectrogram, (224, 224))
        
        # Ensure float32 type
        spectrogram = tf.cast(spectrogram, tf.float32)
        
        # Normalize to [0, 1] range with epsilon to prevent division by zero
        epsilon = 1e-7
        min_val = tf.reduce_min(spectrogram)
        max_val = tf.reduce_max(spectrogram)
        spectrogram = (spectrogram - min_val) / (max_val - min_val + epsilon)
        
        # Ensure label is int32
        label = tf.cast(label, tf.int32)
        
        return spectrogram, label

    except Exception as e:
        logger.error(f"Error preprocessing spectrogram: {e}")
        raise

def load_data(partition_id, num_partitions):
    """Load partitioned dataset with comprehensive error handling."""
    try:
        # Define features explicitly
        features = Features({
            'spectrogram': Array2D(dtype='float32', shape=(None, None)),
            'label': Value(dtype='int32')
        })

        # Load dataset with error checking
        try:
            fds = load_dataset(
                "imagefolder", 
                data_dir="/workspace/axolotl/flowerproject/spectrogram_dataset", 
                features=features
            )
        except Exception as e:
            logger.error(f"Dataset loading error: {e}")
            raise

        # Validate dataset structure
        if "train" not in fds:
            logger.error("No training dataset found")
            raise ValueError("Dataset must contain a 'train' split")

        train_dataset = fds["train"]

        # Apply partitioning with logging
        logger.info(f"Applying IidPartitioner - {num_partitions} partitions")
        partitioner = IidPartitioner(num_partitions=num_partitions)
        partitioner.dataset = train_dataset

        # Load the correct partition
        try:
            partition = partitioner.load_partition(partition_id)
        except Exception as e:
            logger.error(f"Partition loading error for partition {partition_id}: {e}")
            raise

        # Split 80-20 train-test with stratification
        partition_split = partition.train_test_split(test_size=0.3, stratify_by_column="label")
        
        # Create TF datasets with preprocessing and performance optimizations
        train_ds = partition_split["train"].to_tf_dataset(
            columns="spectrogram", label_cols="label", batch_size=64, shuffle=True
        )
        test_ds = partition_split["test"].to_tf_dataset(
            columns="spectrogram", label_cols="label", batch_size=64, shuffle=True
        )

        # Apply preprocessing with error handling and performance optimization
        train_ds = train_ds.map(
            load_and_preprocess_spectrogram, 
            num_parallel_calls=tf.data.AUTOTUNE
        )
        train_ds = train_ds.cache().prefetch(buffer_size=tf.data.AUTOTUNE)

        test_ds = test_ds.map(
            load_and_preprocess_spectrogram, 
            num_parallel_calls=tf.data.AUTOTUNE
        )
        test_ds = test_ds.cache().prefetch(buffer_size=tf.data.AUTOTUNE)

        # Log dataset information
        logger.info(f"Partition {partition_id} loaded successfully")
        logger.info(f"Training dataset size: {sum(1 for _ in train_ds)}")
        logger.info(f"Test dataset size: {sum(1 for _ in test_ds)}")

        return train_ds, test_ds

    except Exception as e:
        logger.error(f"Comprehensive data loading error: {e}")
        raise