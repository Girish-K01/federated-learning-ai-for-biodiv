"""firstapp: A Flower / TensorFlow app."""

from flwr.client import NumPyClient, ClientApp
from flwr.common import Context
from firstapp.task import load_data, load_model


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
        #print("Client received parameters, starting training...")
        self.model.set_weights(parameters)
        #print("Weights set, beginning training")
        self.model.fit(
            self.train_ds,  # Use tf.data.Dataset
            validation_data=self.test_ds,
            epochs=self.epochs,
            verbose=self.verbose,
        )
        #print("Training complete, sending results back")
        return self.model.get_weights(), len(self.train_ds), {}

    def evaluate(self, parameters, config):
        #print("evaluating")
        self.model.set_weights(parameters)
        #print("works1")
        loss, accuracy = self.model.evaluate(self.test_ds, verbose=0)
        #print("works2")
        return loss, len(self.test_ds), {"accuracy": accuracy}


def client_fn(context: Context):
    # Load model and data
    net = load_model()

    partition_id = context.node_config["partition-id"]
    num_partitions = context.node_config["num-partitions"]
    train_ds, test_ds = load_data(partition_id, num_partitions)

    epochs = context.run_config["local-epochs"]
    verbose = context.run_config.get("verbose", 1)

    # Return Client instance
    return FlowerClient(
        net, train_ds, test_ds, epochs, verbose
    ).to_client()


# Flower ClientApp
app = ClientApp(
    client_fn=client_fn,
)
