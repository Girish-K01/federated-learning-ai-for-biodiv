"""firstapp: A Flower / TensorFlow app."""

from typing import List, Tuple
from flwr.common import Context, ndarrays_to_parameters, Metrics
from flwr.server import ServerApp, ServerAppComponents, ServerConfig
from flwr.server.strategy import FedAvg, FedProx
from datasets import load_dataset, Features, Array2D, Value
import tensorflow as tf
from firstapp.task import load_model, load_and_preprocess_spectrogram
import json

def get_evaluate_fn(test_ds):
    """Return a callback that evaluates the global model."""
    def evaluate(server_round, parameters, config):
        """Evaluate the model on local test data."""
        model = load_model()
        lr = 0.001
        # Tiered decay: use base_lr for early rounds, then half, then quarter
        if server_round < 10:
            lr = 0.001
        elif server_round < 15:
            lr = 0.0005
        else:
            lr = 0.00025
        model.set_weights(parameters)
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"]
        )
        model.save_weights('model-bwan.weights.h5')
        loss, accuracy = model.evaluate(test_ds, verbose=0)
        return loss, {"cen_accuracy": accuracy}
    return evaluate

def on_fit_config(server_round: int) -> Metrics:
    """Adjusts learning rate based on current round with tiered decay."""
    lr = 0.001
    # Tiered decay: use base_lr for early rounds, then half, then quarter
    if server_round < 10:
        lr = 0.001
    elif server_round < 15:
        lr = 0.0005
    else:
        lr = 0.00025
    return {"lr": lr, "sr": server_round}

def on_evaluate_config(server_round: int) -> Metrics:
    """Adjusts learning rate based on current round with tiered decay."""
    lr = 0.001
    # Tiered decay: use base_lr for early rounds, then half, then quarter
    if server_round < 10:
        lr = 0.001
    elif server_round < 15:
        lr = 0.0005
    else:
        lr = 0.00025
    return {"lr": lr, "sr": server_round}

def weighted_average(metrics: List[Tuple[int, Metrics]]) -> Metrics:
    """Aggregates metrics from an evaluate round (weighted by number of examples)."""
    accuracies = [num_examples * m["accuracy"] for num_examples, m in metrics]
    total_examples = sum(num_examples for num_examples, _ in metrics)
    return {"accuracy": sum(accuracies) / total_examples}

def fit_metrics_aggregation_fn(metrics: List[Tuple[int, Metrics]]) -> Metrics:
    """Aggregates fit metrics from clients.
    
    For example, here we compute the weighted average training loss.
    Clients are expected to return a metric "loss" in their fit metrics.
    """
    total_loss = 0.0
    total_examples = 0
    for num_examples, m in metrics:
        # Assume each client returns a "loss" key in its metrics dictionary
        client_loss = m.get("loss", 0.0)
        total_loss += num_examples * client_loss
        total_examples += num_examples
    aggregated_loss = total_loss / total_examples if total_examples > 0 else None
    return {"loss": aggregated_loss}

def server_fn(context: Context):
    # Read configuration
    num_rounds = context.run_config["num-server-rounds"]

    # Initialize global model parameters
    parameters = ndarrays_to_parameters(load_model().get_weights())

    features = Features({
    'spectrogram': Array2D(dtype='float32', shape=(None, None)),
    'label': Value(dtype='int32')  # Ensure label is included
    })

    # Load test data for evaluation
    all_data = load_dataset("imagefolder", data_dir="/workspace/axolotl/flowerproject/spectrogram_dataset", features=features)
    test_data = all_data["test"]
    test_ds_s = test_data.to_tf_dataset(
        columns="spectrogram", label_cols="label", batch_size=64, shuffle=True  # Use same batch size as training if possible
    )
    test_ds_s = test_ds_s.map(load_and_preprocess_spectrogram, num_parallel_calls=tf.data.AUTOTUNE)
    test_ds_s = test_ds_s.cache().prefetch(buffer_size=tf.data.AUTOTUNE)

    # Define federated strategy with updated functions
    strategy = FedAvg(
        fraction_fit=1.0,
        fraction_evaluate=1.0,
        min_available_clients=2,
        initial_parameters=parameters,
        evaluate_metrics_aggregation_fn=weighted_average,
        on_fit_config_fn=on_fit_config,               # Activate learning rate decay per round
        on_evaluate_config_fn=on_evaluate_config,
        fit_metrics_aggregation_fn=fit_metrics_aggregation_fn,  # Activate fit metrics aggregation
        evaluate_fn=get_evaluate_fn(test_ds_s),
    )
    config = ServerConfig(num_rounds=num_rounds)
    return ServerAppComponents(strategy=strategy, config=config)

# Create and run ServerApp
app = ServerApp(server_fn=server_fn)
