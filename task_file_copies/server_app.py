"""visionapp: A Flower / TensorFlow app."""

from typing import List, Tuple
from flwr.common import Context, ndarrays_to_parameters, Metrics
from flwr.server import ServerApp, ServerAppComponents, ServerConfig
from flwr.server.strategy import FedAvg
from datasets import load_dataset
import tensorflow as tf
from visionapp.task import load_model, load_and_preprocess_image
import json



def get_evaluate_fn(test_ds):
    """Return a callback that evaluates the global model."""

    def evaluate(server_round, parameters, config):
        """Evaluate the model on local test data."""
        model = load_model()
        model.set_weights(parameters)
        model.save_weights('model-bwvn.weights.h5')
        loss, accuracy = model.evaluate(test_ds, verbose=0)
        # print(accuracy)
        # print(loss)
        return loss,{"cen_accuracy": accuracy}

    return evaluate

def on_fit_config(server_round: int) -> Metrics: # do we want learning rate decay and if so why
    """Adjusts learning rate based on current round."""
    lr = 0.001 # ok so it runs regardless every round
    # Apply a simple learning rate decay
    #we can possibly change other configurations , but it maybe just based on server round -> based on configure_fit function definition
    if server_round > 2:
        lr = 0.0005
    return {"lr": lr}

def weighted_average(metrics: List[Tuple[int, Metrics]]) -> Metrics:
    """Aggregates metrics from an evaluate round."""
    # Loop trough all metrics received compute accuracies x examples
    # Print individual client accuracies
    # for i, (num_examples, m) in enumerate(metrics):
    #     print(f"Client {i+1}: Accuracy = {m['accuracy']:.4f}, Num examples = {num_examples}")
    accuracies = [num_examples * m["accuracy"] for num_examples, m in metrics]
    total_examples = sum(num_examples for num_examples, _ in metrics)
    # Return weighted average accuracy
    return {"accuracy": sum(accuracies) / total_examples}

# def handle_fit_metrics(metrics: List[Tuple[int, Metrics]]) -> Metrics:
#     """Aggregate metrics from a fit round.

#     This function showed a mechanism to communicate almost arbitrary metrics by
#     converting them into a JSON on the ClientApp side. Here that JSON string is
#     deserialized and reinterpreted as a dictionary we can use.
#     """
#     b_values = []
#     for _, m in metrics:
#         my_metric_str = m["my_metric"]
#         # Deserialize JSON and return dict
#         my_metric = json.loads(my_metric_str)
#         b_values.append(my_metric["b"])
#     # Return maximum value from deserialized metrics
#     return {"max_b": max(b_values)}

def server_fn(context: Context):
    # Read from config
    num_rounds = context.run_config["num-server-rounds"]

    # Get parameters to initialize global model
    parameters = ndarrays_to_parameters(load_model().get_weights())

    test_data = load_dataset("imagefolder", data_dir="/workspace/axolotl/flowerproject/dataset_flower")["test"]
    test_ds = test_data.to_tf_dataset(
        columns="image", label_cols="label", batch_size=32, shuffle=True
    )
    test_ds = test_ds.map(load_and_preprocess_image, num_parallel_calls=tf.data.AUTOTUNE)

    # Define strategy
    strategy = strategy = FedAvg(
        fraction_fit=1.0,
        fraction_evaluate=1.0,
        min_available_clients=2,
        initial_parameters=parameters,
        evaluate_metrics_aggregation_fn=weighted_average,
        #on_fit_config_fn=on_fit_config,
        evaluate_fn=get_evaluate_fn(test_ds),
        # fit_metrics_aggregation_fn=handle_fit_metrics,
    )
    config = ServerConfig(num_rounds=num_rounds)

    return ServerAppComponents(strategy=strategy, config=config)

# Create ServerApp
app = ServerApp(server_fn=server_fn)
