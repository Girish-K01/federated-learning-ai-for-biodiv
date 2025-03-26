"""firstapp: A Flower / TensorFlow app."""

from flwr.client import NumPyClient, ClientApp
from flwr.common import Context
import tensorflow as tf
import logging
import os

from firstapp.task import load_data, load_model
from tensorflow.keras.callbacks import ModelCheckpoint, ReduceLROnPlateau, EarlyStopping

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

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

    def fit(self, parameters, config):
        """Train the model with local data."""
        try:
            # Set current model parameters
            self.model.set_weights(parameters)

            # Dynamic learning rate from config
            lr = config.get("lr", 0.001)
            self.model.compile(
                optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
                loss="sparse_categorical_crossentropy",
                metrics=["accuracy"]
            )

            # Create a unique folder for this client if it doesn't exist
            save_dir = os.path.join("./runtime_model_saves_audio/")
            model_filename = f'client_{self.pid}_best_model_round{config.get("sr", 0)}.h5'
            os.makedirs(save_dir, exist_ok=True)
            final_path = os.path.join(save_dir, model_filename)

            # Define callbacks with more robust configuration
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
                    patience=3,  # Slightly more aggressive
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

            # Log training details
            logger.info(f"Client {self.pid} starting training - LR: {lr}, Epochs: {self.epochs}")

            # Fit the model and capture the training history
            history = self.model.fit(
                self.train_ds,
                validation_data=self.test_ds,
                epochs=self.epochs,
                verbose=self.verbose,
                callbacks=callbacks
            )

            # Ensure the best model is loaded
            if os.path.exists(final_path):
                self.model.load_weights(final_path)

            # Retrieve final training metrics
            train_loss = history.history.get("loss", [float('inf')])[-1]
            train_accuracy = history.history.get("accuracy", [0])[-1]

            # Return updated weights, number of training examples, and metrics
            num_examples = sum(1 for _ in self.train_ds)
            
            logger.info(f"Client {self.pid} training complete - Loss: {train_loss}, Accuracy: {train_accuracy}")

            return self.model.get_weights(), num_examples, {
                "loss": train_loss, 
                "accuracy": train_accuracy
            }

        except Exception as e:
            logger.error(f"Training error on client {self.pid}: {e}")
            raise

    def evaluate(self, parameters, config):
        """Evaluate the model on local test data."""
        try:
            # Set current model parameters
            self.model.set_weights(parameters)
            
            # Dynamic learning rate from config
            lr = config.get("lr", 0.001)
            self.model.compile(
                optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
                loss="sparse_categorical_crossentropy",
                metrics=["accuracy"]
            )

            # Evaluate and log results
            loss, accuracy = self.model.evaluate(self.test_ds, verbose=0)
            
            logger.info(f"Client {self.pid} evaluation - Loss: {loss}, Accuracy: {accuracy}")
            
            return loss, sum(1 for _ in self.test_ds), {"accuracy": accuracy}

        except Exception as e:
            logger.error(f"Evaluation error on client {self.pid}: {e}")
            raise


def client_fn(context: Context):
    """Create a client for federated training."""
    try:
        # Load model and partitioned data
        net = load_model()

        partition_id = context.node_config["partition-id"]
        num_partitions = context.node_config["num-partitions"]
        train_ds, test_ds = load_data(partition_id, num_partitions)

        epochs = context.run_config.get("local-epochs", 10)  # Default 10 epochs
        verbose = context.run_config.get("verbose", 1)  # Default verbose=1

        logger.info(f"Creating client for partition {partition_id}")

        # Return Client instance
        return FlowerClient(
            net, train_ds, test_ds, epochs, verbose, partition_id
        ).to_client()

    except Exception as e:
        logger.error(f"Client function error: {e}")
        raise


# Flower ClientApp
app = ClientApp(
    client_fn=client_fn,
)