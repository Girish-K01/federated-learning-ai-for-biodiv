"""visionapp: A Flower / TensorFlow app for camera trap federated learning."""

from flwr.client import NumPyClient, ClientApp
from flwr.common import Context, Parameters, parameters_to_ndarrays
import tensorflow as tf
from visionapp.task import load_data, load_model, create_day_night_aware_model
from tensorflow.keras.callbacks import ModelCheckpoint, ReduceLROnPlateau, EarlyStopping
import os
import numpy as np

# Define Flower Client and client_fn
class FlowerClient(NumPyClient):
    def __init__(
        self, model, train_ds, test_ds, epochs, verbose, pid
    ):
        self.model = model
        self.train_ds = train_ds
        self.test_ds = test_ds
        self.epochs = epochs
        self.verbose = verbose
        self.pid = pid
        self.bn_layer_indices = None  # Will identify BN layers during first fit

    def get_bn_layer_indices(self):
        """Identify batch normalization layers in the model."""
        if self.bn_layer_indices is None:
            layer_names = [layer.name for layer in self.model.layers]
            # Find batch normalization layers
            self.bn_layer_indices = [
                i for i, name in enumerate(layer_names) 
                if "batch_normalization" in name or "bn" in name.lower()
            ]
            print(f"Client {self.pid}: Identified BN layers at indices: {self.bn_layer_indices}")
        return self.bn_layer_indices

    def fit(self, parameters, config):
        """Train the model with local data, preserving local batch norm parameters."""
        # Get current weights to preserve BN layers
        current_weights = self.model.get_weights()
        
        # Get batch normalization layer indices
        bn_indices = self.get_bn_layer_indices()
        
        # Load global model parameters
        new_weights = parameters_to_ndarrays(parameters)
        
        # FedBN: Keep local batch normalization parameters
        for i in bn_indices:
            if i < len(new_weights) and i < len(current_weights):
                new_weights[i] = current_weights[i]
        
        # Set weights with preserved BN layers
        self.model.set_weights(new_weights)

        # Get learning rate and other training parameters from config
        lr = config.get("lr", 0.001)
        local_epochs = config.get("local_epochs", self.epochs)
        batch_size = config.get("batch_size", 32)
        # clahe_clip_limit = config.get("clahe_clip_limit", 3.0)
        # bilateral_sigma = config.get("bilateral_sigma", 1.5)
        server_round = config.get("server_round", 0)
        
        self.model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"]
        )

        # Create directory for model checkpoints
        save_dir = os.path.join("./runtime_models/runtime_model_saves/")
        model_filename = f'client_{self.pid}_best_model_round_{server_round}.h5'
        os.makedirs(save_dir, exist_ok=True)
        final_path = os.path.join(save_dir, model_filename)

        # Define callbacks with appropriate monitoring for camera trap data
        callbacks = [
            ModelCheckpoint(
                filepath=final_path,
                monitor="val_accuracy",
                verbose=0,
                save_best_only=True,
                mode='max',
                save_format="h5"
            ),
            ReduceLROnPlateau(
                monitor='val_accuracy',
                factor=0.5,
                patience=3,  # Reduced patience for faster adaptation
                verbose=0,
                min_lr=1e-5,
                mode='max'
            ),
            EarlyStopping(
                monitor='val_accuracy',
                restore_best_weights=True,
                patience=5,
                verbose=0,
                mode='max'
            )
        ]
        
        # Fit the model and capture the training history
        history = self.model.fit(
            self.train_ds,
            validation_data=self.test_ds,
            epochs=local_epochs,
            verbose=self.verbose,
            callbacks=callbacks
        )

        # Load best model weights if available
        if os.path.exists(final_path):
            self.model.load_weights(final_path)

        # Calculate metrics
        train_loss = history.history["loss"][-1]
        train_accuracy = history.history["accuracy"][-1]
        val_accuracy = history.history["val_accuracy"][-1]
        
        # Count examples
        num_examples = sum(1 for _ in self.train_ds) * batch_size
        
        # Return metrics specifically for camera trap model
        metrics = {
            "loss": float(train_loss),
            "accuracy": float(train_accuracy),
            "val_accuracy": float(val_accuracy),
            "model_id": self.pid,  # Needed for FedBN to track client models
            "bn_indices": bn_indices  # Share BN indices with server
        }
        
        return self.model.get_weights(), num_examples, metrics

    def evaluate(self, parameters, config):
        """Evaluate the model on local test data with day/night awareness."""
        # Get current weights to preserve BN layers for evaluation
        current_weights = self.model.get_weights()
        
        # Get batch normalization layer indices
        bn_indices = self.get_bn_layer_indices()
        
        # Load global model parameters
        new_weights = parameters_to_ndarrays(parameters)
        
        # FedBN: Keep local batch normalization parameters for evaluation
        for i in bn_indices:
            if i < len(new_weights) and i < len(current_weights):
                new_weights[i] = current_weights[i]
        
        # Set weights with preserved BN layers
        self.model.set_weights(new_weights)
        
        # Get learning rate from config
        lr = config.get("lr", 0.001)
        
        self.model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"]
        )
        
        # Evaluate the model
        loss, accuracy = self.model.evaluate(self.test_ds, verbose=0)
        
        # Calculate number of examples
        num_examples = sum(1 for _ in self.test_ds) * self.test_ds._batch_size
        
        # Return metrics
        return loss, num_examples, {
            "accuracy": float(accuracy),
            "model_id": self.pid  # Needed for FedBN
        }


def client_fn(context: Context):
    """Create a client for federated training with camera-trap optimizations."""
    # Load optimized model for camera trap data
    net = create_day_night_aware_model()  # Use the optimized model directly

    # Get partition information
    partition_id = context.node_config["partition-id"]
    num_partitions = context.node_config["num-partitions"]
    
    # Load partitioned data with enhanced preprocessing
    train_ds, test_ds = load_data(partition_id, num_partitions)

    # Get training parameters
    epochs = context.run_config.get("local-epochs", 3)
    verbose = context.run_config.get("verbose", 1)

    # Return Client instance
    return FlowerClient(
        net, train_ds, test_ds, epochs, verbose, partition_id
    ).to_client()


# Flower ClientApp
app = ClientApp(
    client_fn=client_fn,
)