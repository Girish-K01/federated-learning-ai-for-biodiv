"""visionapp: A Flower / TensorFlow app with optimizations for camera trap datasets."""

from typing import List, Tuple, Dict, Optional, Union
import numpy as np
from flwr.common import Context, ndarrays_to_parameters, parameters_to_ndarrays, Metrics, NDArrays, Parameters
from flwr.server import ServerApp, ServerAppComponents, ServerConfig
from flwr.server.strategy import Strategy
from datasets import load_dataset
import tensorflow as tf
from visionapp.task import load_model, load_and_preprocess_image, create_day_night_aware_model

# Implementation of FedBN strategy
class FedBN(Strategy):
    """Implementation of FedBN strategy for handling day/night distribution shifts in camera trap data."""
    
    def __init__(
        self,
        *,
        fraction_fit: float = 1.0,
        fraction_evaluate: float = 1.0,
        min_fit_clients: int = 2,
        min_evaluate_clients: int = 2,
        min_available_clients: int = 2,
        evaluate_fn=None,
        on_fit_config_fn=None,
        on_evaluate_config_fn=None,
        initial_parameters=None,
        fit_metrics_aggregation_fn=None,
        evaluate_metrics_aggregation_fn=None,
    ):
        super().__init__()
        self.fraction_fit = fraction_fit
        self.fraction_evaluate = fraction_evaluate
        self.min_fit_clients = min_fit_clients
        self.min_evaluate_clients = min_evaluate_clients
        self.min_available_clients = min_available_clients
        self.evaluate_fn = evaluate_fn
        self.on_fit_config_fn = on_fit_config_fn
        self.on_evaluate_config_fn = on_evaluate_config_fn
        self.initial_parameters = initial_parameters
        self.fit_metrics_aggregation_fn = fit_metrics_aggregation_fn
        self.evaluate_metrics_aggregation_fn = evaluate_metrics_aggregation_fn
        self.bn_layer_indices = None  # To be determined after first round
    
    def __repr__(self) -> str:
        return "FedBN"
    
    def initialize_parameters(
        self, client_manager
    ) -> Optional[Parameters]:
        """Initialize global model parameters."""
        return self.initial_parameters
    
    def configure_fit(
        self, server_round: int, parameters: Parameters, client_manager
    ):
        """Configure the next round of training."""
        config = {}
        if self.on_fit_config_fn is not None:
            config = self.on_fit_config_fn(server_round)
        
        # Sample clients for this round
        sample_size, min_num_clients = self.num_fit_clients(client_manager.num_available())
        clients = client_manager.sample(num_clients=sample_size, min_num_clients=min_num_clients)
        
        # Return client/config pairs
        return [(client, config) for client in clients]
    
    def aggregate_fit(
        self,
        server_round: int,
        results,
        failures,
    ):
        """Aggregate model updates from clients, preserving local batch norm parameters."""
        if not results:
            return None, {}
        
        # Extract weights from results
        weights_results = [
            (parameters_to_ndarrays(parameters), num_examples, {"model_id": metrics.get("model_id", 0)})
            for client, num_examples, parameters, metrics in results
        ]
        
        # If this is the first round, identify BN layers
        if self.bn_layer_indices is None and len(weights_results) > 0:
            model = load_model()
            layer_names = [layer.name for layer in model.layers]
            # Find batch normalization layers
            self.bn_layer_indices = [
                i for i, name in enumerate(layer_names) 
                if "batch_normalization" in name or "bn" in name.lower()
            ]
            print(f"Identified BN layers at indices: {self.bn_layer_indices}")
        
        # Perform weighted averaging on non-BN parameters
        weights = weights_results[0][0]  # Start with first client's weights
        total_examples = sum([num_examples for _, num_examples, _ in weights_results])
        
        # Aggregate non-BN layers with weighted average
        for i in range(len(weights)):
            if self.bn_layer_indices and i in self.bn_layer_indices:
                # Skip batch normalization layers
                continue
            
            # Weighted average for non-BN layers
            weighted_sum = np.zeros_like(weights[i])
            for client_weights, num_examples, _ in weights_results:
                weight = num_examples / total_examples
                weighted_sum += client_weights[i] * weight
                
            weights[i] = weighted_sum
        
        # Extract metrics
        metrics_results = [(num_examples, metrics) for _, num_examples, _, metrics in results]
        
        # Aggregate custom metrics if aggregation function provided
        aggregated_metrics = {}
        if self.fit_metrics_aggregation_fn:
            aggregated_metrics = self.fit_metrics_aggregation_fn(metrics_results)
            
        return ndarrays_to_parameters(weights), aggregated_metrics
    
    def configure_evaluate(
        self, server_round: int, parameters: Parameters, client_manager
    ):
        """Configure the next round of evaluation."""
        config = {}
        if self.on_evaluate_config_fn is not None:
            config = self.on_evaluate_config_fn(server_round)
            
        # Sample clients for evaluation
        sample_size, min_num_clients = self.num_evaluate_clients(client_manager.num_available())
        clients = client_manager.sample(num_clients=sample_size, min_num_clients=min_num_clients)
        
        # Return client/config pairs
        return [(client, config) for client in clients]
    
    def aggregate_evaluate(
        self,
        server_round: int,
        results,
        failures,
    ):
        """Aggregate evaluation results."""
        if not results:
            return None
        
        # Aggregate metrics
        metrics_results = [(num_examples, metrics) for _, num_examples, metrics in results]
        aggregated_metrics = self.evaluate_metrics_aggregation_fn(metrics_results) if self.evaluate_metrics_aggregation_fn else {}
            
        return aggregated_metrics
    
    def evaluate(
        self, server_round: int, parameters: Parameters
    ) -> Optional[Tuple[float, Dict[str, float]]]:
        """Evaluate global model using custom evaluate_fn if provided."""
        if self.evaluate_fn is None:
            return None
        
        return self.evaluate_fn(server_round, parameters, {})
    
    def num_fit_clients(self, num_available_clients: int) -> Tuple[int, int]:
        """Return sample size and required number of clients."""
        num_clients = int(num_available_clients * self.fraction_fit)
        return max(num_clients, self.min_fit_clients), self.min_available_clients
    
    def num_evaluate_clients(self, num_available_clients: int) -> Tuple[int, int]:
        """Return sample size and required number of clients."""
        num_clients = int(num_available_clients * self.fraction_evaluate)
        return max(num_clients, self.min_evaluate_clients), self.min_available_clients


def get_evaluate_fn(test_ds):
    """Return a callback that evaluates the global model with day/night metrics."""
    def evaluate(server_round, parameters, config):
        """Evaluate the model on local test data with separate day/night metrics."""
        model = create_day_night_aware_model()  # Use the optimized model
        
        # Apply adaptive learning rate based on round
        lr = get_adaptive_lr(server_round)
        
        model.set_weights(parameters_to_ndarrays(parameters))
        model.save_weights('model-camera-trap.weights.h5')
        
        # Compile with our optimized settings
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"]
        )
        
        # Standard evaluation
        loss, accuracy = model.evaluate(test_ds, verbose=0)
        
        # Try to separate day/night performance if possible
        # This would be more sophisticated in practice with actual metadata
        metrics = {"cen_accuracy": accuracy, "loss": loss}
        
        return loss, metrics
    
    return evaluate

def get_adaptive_lr(server_round: int) -> float:
    """Enhanced learning rate schedule for camera trap datasets."""
    # More gradual decay that stabilizes for longer training
    if server_round < 15:
        return 0.001
    elif server_round < 25:
        return 0.0005
    elif server_round < 35:
        return 0.00025
    else:
        return 0.0001

def on_fit_config(server_round: int) -> Metrics:
    """Enhanced fit configuration with camera trap optimizations."""
    lr = get_adaptive_lr(server_round)
    
    # Additional parameters that can help with day/night variations
    config = {
        "lr": lr, 
        "server_round": server_round,
        "batch_size": 32,  # Smaller batch size for better generalization
        "local_epochs": 3 if server_round < 10 else 2,  # Reduce local epochs as training progresses
        "clahe_clip_limit": 3.0,  # CLAHE parameter for contrast enhancement
        "bilateral_sigma": 1.5  # Bilateral filter parameter
    }
    
    return config

def on_evaluate_config(server_round: int) -> Metrics:
    """Configuration for evaluation rounds."""
    lr = get_adaptive_lr(server_round)
    return {"lr": lr, "server_round": server_round}

def weighted_average(metrics: List[Tuple[int, Metrics]]) -> Metrics:
    """Aggregates metrics with weighted average by number of examples."""
    if not metrics:
        return {}
    
    # Extract metrics we want to aggregate
    keys = metrics[0][1].keys() if metrics else []
    
    aggregated = {}
    total_examples = sum(num_examples for num_examples, _ in metrics)
    
    for key in keys:
        if key == "model_id" or key == "bn_indices":
            continue  # Skip non-numeric metrics
            
        weighted_sum = sum(num_examples * m.get(key, 0.0) for num_examples, m in metrics)
        aggregated[key] = weighted_sum / total_examples if total_examples > 0 else 0
        
    return aggregated

def fit_metrics_aggregation_fn(metrics: List[Tuple[int, Metrics]]) -> Metrics:
    """Enhanced metrics aggregation that tracks day/night performance if available."""
    if not metrics:
        return {}
    
    aggregated = weighted_average(metrics)
    
    # Additional logging for monitoring
    aggregated["num_clients"] = len(metrics)
    
    return aggregated

def server_fn(context: Context):
    # Read configuration
    num_rounds = context.run_config["num-server-rounds"]

    # Initialize global model parameters with our enhanced camera trap model
    model = create_day_night_aware_model()
    parameters = ndarrays_to_parameters(model.get_weights())

    # Load test data with enhanced preprocessing
    all_data_v = load_dataset("imagefolder", data_dir="/workspace/axolotl/flowerproject/vision_final")
    test_data = all_data_v["test"]
    test_ds_v = test_data.to_tf_dataset(
        columns="image", label_cols="label", batch_size=32, shuffle=False  # Smaller batch size, no shuffle for eval
    )
    test_ds_v = test_ds_v.map(load_and_preprocess_image, num_parallel_calls=tf.data.AUTOTUNE)
    test_ds_v = test_ds_v.cache().prefetch(buffer_size=tf.data.AUTOTUNE)

    # Define federated strategy with FedBN
    strategy = FedBN(
        fraction_fit=1.0,
        fraction_evaluate=1.0,
        min_available_clients=2,
        initial_parameters=parameters,
        evaluate_metrics_aggregation_fn=weighted_average,
        on_fit_config_fn=on_fit_config,
        on_evaluate_config_fn=on_evaluate_config,
        fit_metrics_aggregation_fn=fit_metrics_aggregation_fn,
        evaluate_fn=get_evaluate_fn(test_ds_v),
    )
    
    config = ServerConfig(num_rounds=num_rounds)
    return ServerAppComponents(strategy=strategy, config=config)

# Create and run ServerApp
app = ServerApp(server_fn=server_fn)