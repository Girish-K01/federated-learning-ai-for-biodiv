"""visionapp: A Flower / TensorFlow app."""

from flwr.client import NumPyClient, ClientApp
from flwr.common import Context
import tensorflow as tf
from visionapp.task import load_data, load_model
from tensorflow.keras.callbacks import ModelCheckpoint, ReduceLROnPlateau, EarlyStopping
import os

# Define Flower Client and client_fn
class FlowerClient(NumPyClient):
    def __init__(
        self, model, train_ds, test_ds, epochs, verbose, pid, context
    ):
        self.client_state = context
        self.model = model
        self.train_ds = train_ds
        self.test_ds = test_ds
        self.epochs = epochs
        self.verbose = verbose
        self.pid = pid

    def fit(self, parameters, config):
        """Train the model with local data."""
        # Set current model parameters
        self.model.set_weights(parameters)

        self.model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=config["lr"]),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"]
        )

        # Retrieve client id from config if available
        client_id = self.pid
        # Create a unique folder for this client if it doesn't exist
        save_dir = os.path.join("./runtime_model_saves/")
        model_filename = f'client_{client_id}_best_model{config["sr"]}.h5'
        os.makedirs(save_dir, exist_ok=True)
        final_path = os.path.join(save_dir, model_filename)

        # Define callbacks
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
                patience=5,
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
            epochs=self.epochs,
            verbose=self.verbose,
            callbacks = callbacks
        )

        # **Ensure the best model is loaded before returning weights**
        if os.path.exists(final_path):
            self.model.load_weights(final_path)  # Load best model weights

        # Retrieve the final training loss from the history
        train_loss = history.history["loss"][-1]
        
        # Return updated weights, number of training examples, and metrics (including training loss)
        num_examples = sum(1 for _ in self.train_ds)
        return self.model.get_weights(), num_examples, {"loss": train_loss}

    def evaluate(self, parameters, config):
        """Evaluate the model on local test data."""
        self.model.set_weights(parameters)
        self.model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=config["lr"]),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"]
        )
        loss, accuracy = self.model.evaluate(self.test_ds, verbose=0)
        return loss, sum(1 for _ in self.test_ds), {"accuracy": accuracy}


def client_fn(context: Context):
    """Create a client for federated training."""
    # Load model and partitioned data
    net = load_model()

    partition_id = context.node_config["partition-id"]
    num_partitions = context.node_config["num-partitions"]
    train_ds, test_ds = load_data(partition_id, num_partitions)

    epochs = context.run_config["local-epochs"]
    verbose = context.run_config.get("verbose", 1)  # Default verbose=1

    # Return Client instance
    return FlowerClient(
        net, train_ds, test_ds, epochs, verbose, partition_id, context
    ).to_client()


# Flower ClientApp
app = ClientApp(
    client_fn=client_fn,
)
