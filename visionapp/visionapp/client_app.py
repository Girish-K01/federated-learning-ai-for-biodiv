"""visionapp: A Flower / TensorFlow app."""

from flwr.client import NumPyClient, ClientApp
from flwr.common import Context

from visionapp.task import load_data, load_model


# Define Flower Client and client_fn
class FlowerClient(NumPyClient):
    def __init__(
        self, model, train_ds, test_ds, epochs, verbose
    ):
        self.model = model
        self.train_ds = train_ds
        self.test_ds = test_ds
        self.epochs = epochs
        self.verbose = verbose

    def fit(self, parameters, config):
        """Train the model with local data."""
        # print(config) # to check learning rate decay
        #use model.compile here to use the dynamic learning rate or other configurations from config
        self.model.set_weights(parameters)
        
        self.model.fit(
            self.train_ds,
            epochs=self.epochs,
            verbose=self.verbose,
        )
        
        return self.model.get_weights(), sum(1 for _ in self.train_ds), {}

    def evaluate(self, parameters, config):
        """Evaluate the model on local test data."""
        self.model.set_weights(parameters)
        loss, accuracy = self.model.evaluate(self.test_ds, verbose=0)
        # print(accuracy)
        # print(loss)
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
        net, train_ds, test_ds, epochs, verbose
    ).to_client()


# Flower ClientApp
app = ClientApp(
    client_fn=client_fn,
)
