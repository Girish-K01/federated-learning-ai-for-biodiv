# Federated Learning for Biodiversity Conservation

A multimodal federated learning framework for wildlife monitoring using camera trap images and audio spectrograms. This project demonstrates how federated aggregation (FedAvg) can produce well-generalized models from locally overfitted client models while preserving data privacy. 

Note: We would like to thank the flower team for making this experiment possible. (https://github.com/adap/flower)
Their Federated Learning framework can be found in the above link.

## Project Overview

This project implements a privacy-preserving federated learning pipeline for biodiversity monitoring, enabling collaborative model training across distributed edge devices without centralizing sensitive wildlife data. The framework was developed and tested on NVIDIA DGX infrastructure using containerized deployment with the Flower federated learning framework.

### Key Results

**Audio Spectrogram Classification:**
- **Centralized (Aggregated) Accuracy**: 87.65% - *the actual generalization performance*
- **Distributed (Local) Accuracy**: 94.96% - *averaged local client accuracy (overfitted)*
- **Model**: Lightweight CNN (<2MB)
- **Dataset**: 18,200 spectrogram samples

**Camera Trap Visual Recognition:**
- **Centralized (Aggregated) Accuracy**: 69.92% - *the actual generalization performance*  
- **Distributed (Local) Accuracy**: 93.82% - *averaged local client accuracy (overfitted)*
- **Model**: MobileNetV3 (<2MB)
- **Dataset**: 50,000 images

### Understanding the Metrics

**Important Clarification:**

- **Distributed Accuracy** (~94%): The averaged accuracy of individual client models trained on small data partitions. Due to the lightweight model constraints (<2MB) and limited local data, these models significantly overfit to their local datasets.

- **Centralized/Aggregated Accuracy** (~70-88%): The accuracy of the **global model whose weights are aggregated via FedAvg**. This model is never directly trained - its weights are the result of federated averaging across client updates. This represents the **true generalization performance** and demonstrates the implicit regularization effect of federated aggregation.

**Key Insight**: Despite local clients overfitting (94% local accuracy), the FedAvg aggregation process produces a more robust, generalized model (70-88% test accuracy) without accessing centralized data. This demonstrates federated learning's ability to extract generalizable patterns while maintaining data privacy.

## Detailed Results

### Audio Spectrogram Model (20 Rounds, ~83 minutes)

| Metric | Value | Details |
|--------|-------|---------|
| **Final Centralized Accuracy** | **87.65%** | Global aggregated model (true performance) |
| Final Distributed Accuracy | 94.96% | Averaged local client accuracy (overfitted) |
| Initial Centralized Loss | 3.69 | Round 0 |
| Final Centralized Loss | 0.40 | Round 20 |
| Loss Reduction | 89.2% | Over 20 rounds |
| Performance Gap | 7.31% | Distributed - Centralized (overfitting gap) |

**Training Characteristics:**
- Consistent convergence with some fluctuations (rounds 7-8, 12-13, 15-16)
- Rapid early improvement (rounds 1-10)
- Gradual refinement in later rounds (11-20)

### Camera Trap Visual Model (30 Rounds, ~4.58 hours)

| Metric | Value | Details |
|--------|-------|---------|
| **Final Centralized Accuracy** | **69.92%** | Global aggregated model (true performance) |
| Final Distributed Accuracy | 93.82% | Averaged local client accuracy (overfitted) |
| Initial Centralized Loss | 5.68 | Round 0 |
| Final Centralized Loss | 1.52 | Round 30 |
| Loss Reduction | 73.3% | Over 30 rounds |
| Performance Gap | 23.9% | Distributed - Centralized (overfitting gap) |

**Training Characteristics:**
- Notable fluctuations during aggregation (rounds 6-7, 8-9, 11-12, 18-19, 23-24, 25-26, 27-30)
- Accuracy maintained upward trend despite loss oscillations
- Larger overfitting gap suggests more challenging task or suboptimal preprocessing

## Technical Insights

### Why the Performance Gap?

The significant difference between distributed and centralized accuracy reveals important federated learning dynamics:

1. **Local Overfitting**: Lightweight models (<2MB) trained on small data partitions naturally overfit
2. **Implicit Regularization**: FedAvg aggregation acts as a regularizer, averaging out overfitted patterns
3. **Generalization Through Aggregation**: The global model learns robust features common across partitions
4. **Privacy-Accuracy Tradeoff**: Achieved 70-88% generalized accuracy without centralizing data

### Model Architecture Constraints

- **Size Limit**: <2MB for edge deployment feasibility
- **Architecture**: MobileNetV3 (vision), Lightweight CNN (audio)
- **Tradeoff**: Small models enable edge deployment but increase overfitting risk
- **Mitigation**: Federated aggregation provides implicit regularization

## Architecture

### System Components

```
federated-learning-pipeline/
├── client.py              # Local training on partitioned datasets
├── server.py              # Orchestrates FL, manages FedAvg aggregation
├── task.py                # Model loading, data partitioning, preprocessing
├── pyproject.toml         # Configuration and dependency management
├── Dockerfile             # Containerized environment
└── models/
    ├── model-mobilenetv3.json    # Vision model architecture
    ├── model-mobilenetv3.h5      # Vision model weights
    └── [audio model files]       # Audio model files
```
## Federated-learning-pipeline is a sample app name, in  this repo app names I created are - FirstApp, FedProxApp, and VisionApp, all are experimental, dealing with one of the datasets and different strategies, to run the app, go to the folder and run "flwr run ." or specify app name in flwr run in the main directory like "flwr run firstapp"
### Federated Learning Workflow

1. **Initialization**: Server loads pretrained model and initializes global weights
2. **Client Selection**: Server selects clients for training round
3. **Local Training**: 
   - Each client receives global model weights
   - Trains on local IID partition (80% train, 20% validation)
   - Uses callbacks: ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
4. **Weight Aggregation**: Server aggregates client weights using FedAvg
5. **Global Evaluation**: Aggregated model evaluated on central test set (20% of total data)
6. **Iteration**: Repeat for configured rounds with tiered learning rate decay

### Data Partitioning Strategy

- **Overall Split**: 60% train, 20% validation, 20% test
- **Client Partitioning**: IID (Independent and Identically Distributed)
- **Local Split**: Each client's partition split 80-20 train-validation
- **Rationale**: IID partitioning for initial exploration; non-IID left for future work

## Technical Stack

### Hardware
- **Infrastructure**: NVIDIA DGX Server (remote access via VIT)
- **GPU**: NVIDIA Tesla V100 (32GB)
  - 5,120 Tensor Cores for mixed precision training
  - 40,960 CUDA Cores
  - NVLink for multi-GPU communication
- **CPU**: Dual Intel Xeon processors
- **Memory**: 64GB allocated RAM
- **Storage**: Persistent SSD storage

### Software Environment
- **Python**: 3.10
- **Federated Learning**: Flower (flwr), TensorFlow Federated
- **Deep Learning**: TensorFlow 2.14 with mixed precision (mixed_float16)
- **Optimization**: CUDA 11.8, cuDNN 8.x, XLA JIT compilation
- **Containerization**: Docker
- **Data Processing**: Hugging Face Datasets, flwr_datasets

### Training Configuration

**Audio Model:**
- Rounds: 20
- Local Epochs: 15 per round
- Batch Size: 64
- Clients: 5 (GPU simulation mode)
- Strategy: FedAvg
- Learning Rate: Tiered decay (0.001 → 0.0005 → 0.00025)

**Vision Model:**
- Rounds: 30
- Local Epochs: 15 per round  
- Batch Size: 64
- Clients: 5 (GPU simulation mode)
- Strategy: FedAvg
- Learning Rate: Tiered decay (0.001 → 0.0005 → 0.00025)

### Callbacks and Optimization
- **ModelCheckpoint**: Save best model based on validation accuracy
- **EarlyStopping**: Stop if validation accuracy plateaus (patience=5)
- **ReduceLROnPlateau**: Reduce learning rate by 0.5 if no improvement
- **Mixed Precision**: float16 for faster computation
- **XLA**: JIT compilation for TensorFlow operations

## Getting Started

### Prerequisites
- Docker with GPU support (nvidia-docker)
- NVIDIA GPU with CUDA 11.8 support
- Python 3.10+
- Sufficient storage for datasets

### Installation

```bash
# Clone the repository
git clone <repository-url>
cd federated-learning-biodiversity

# Build Docker container
docker build -t federated-learning .

# Run container with GPU access
docker run --gpus all -v $(pwd):/workspace -it federated-learning
```

### Dataset Preparation

Place your datasets in the appropriate directories:
```bash
# Audio spectrograms
/workspace/specto_dataset_large/

# Camera trap images
/workspace/vision_final/
```

Datasets should follow ImageFolder structure:
```
dataset/
├── train/
│   ├── class1/
│   ├── class2/
│   └── ...
└── test/
    ├── class1/
    ├── class2/
    └── ...
```

### Configuration

Edit `pyproject.toml` to adjust parameters:

```toml
[tool.flwr.federations.local-simulation]
options.num-server-rounds = 20
options.local-epochs = 15
options.batch-size = 64
options.num-supernodes = 5
```

### Running Experiments

```bash
# Start federated learning simulation
flwr run .

# Monitor training in real-time
# Server logs will show centralized accuracy per round
# Client logs will show local training progress
```

### Model Outputs

Trained models are saved to:
```bash
# Client best models (per round)
./runtime_models/runtime_model_saves_audio/client_{id}_best_model{round}.h5
./runtime_models/runtime_model_saves_vision/client_{id}_best_model{round}.h5

# Final aggregated global model weights
./model-bwvn.weights.h5
```

## Key Findings

### 1. Federated Aggregation as Regularization

The 7-24% gap between distributed and centralized accuracy demonstrates FedAvg's implicit regularization effect. Local models overfit to small partitions, but aggregation extracts generalizable patterns.

### 2. Privacy-Preserved Generalization

Achieved 70-88% generalization accuracy without centralizing sensitive wildlife data:
- **Audio**: 87.65% (competitive performance)
- **Vision**: 69.92% (room for improvement)

### 3. Model-Dataset Alignment

Audio model performed significantly better (87.65% vs 69.92%), suggesting:
- Better model architecture fit for spectrograms
- More effective preprocessing pipeline
- Potentially easier classification task

### 4. Lightweight Models Enable Edge Deployment

Sub-2MB models are deployable on resource-constrained edge devices, though they increase overfitting risk. Federated aggregation mitigates this limitation.

## Project Status & Limitations

This is an **exploratory research project** completed within a 5-month timeline (Jan-May 2025). While results demonstrate federated learning viability for wildlife monitoring, several areas remain unexplored due to time constraints.

### Completed Work

- [x] End-to-end federated learning pipeline with Flower
- [x] Multi-modal support (visual + audio)
- [x] Lightweight model implementations (<2MB)
- [x] GPU-accelerated training on DGX infrastructure
- [x] IID data partitioning
- [x] FedAvg aggregation strategy
- [x] Tiered learning rate scheduling
- [x] Comprehensive evaluation and documentation

### Limitations & Future Directions

**Model Exploration:**
- Only tested MobileNetV3 (vision) and basic CNN (audio)
- Other lightweight architectures unexplored (EfficientNet-Lite, SqueezeNet variants)
- Limited hyperparameter tuning

**Federated Strategies:**
- Only FedAvg tested
- Advanced strategies unexplored: FedProx, FedNova, FedOpt, FedBN, Scaffold
- No adaptive aggregation methods

**Data Partitioning:**
- Only IID partitioning tested
- Non-IID scenarios critical for real-world deployment
- Imbalanced data handling not explored

**Preprocessing & Augmentation:**
- Vision model preprocessing may be suboptimal (69.92% accuracy)
- Data augmentation strategies not fully explored
- Spectrogram generation parameters not tuned

**Model Performance:**
- Vision model (69.92%) has significant improvement potential
- Gap suggests preprocessing or architecture mismatch
- More experimentation needed for optimal configuration

**Privacy & Security:**
- Differential privacy not implemented
- Secure aggregation not tested
- Privacy-utility tradeoffs not analyzed

**Real-World Deployment:**
- Tested only in simulation environment
- Edge device deployment not validated
- Communication efficiency not optimized
- Asynchronous federated learning not explored

### Recommended Next Steps

1. **Improve Vision Model**: Experiment with preprocessing, augmentation, and alternative architectures
2. **Test Advanced Strategies**: Implement FedProx for heterogeneous clients
3. **Non-IID Experiments**: Simulate real-world data distribution scenarios
4. **Differential Privacy**: Add privacy guarantees with DP-SGD
5. **Real Hardware Testing**: Deploy on actual edge devices (Raspberry Pi, Jetson Nano)
6. **Extended Evaluation**: Test on additional biodiversity datasets

## Datasets

### Audio Spectrogram Classification
- **Size**: 18,200 samples
- **Task**: Wildlife sound event detection
- **Format**: Spectrogram images from audio recordings
- **Split**: 60% train, 20% val, 20% test (overall)

### Camera Trap Animal Identification  
- **Size**: 50,000 images
- **Task**: Multi-class species classification
- **Format**: RGB images, preprocessed to 224×224
- **Split**: 60% train, 20% val, 20% test (overall)

## Team & Acknowledgments

**Team:**
- **Project Lead**: Led technical implementation and team coordination
- **Team Size**: 3 members
- **Duration**: January 2025 - May 2025
- **Institution**: Vellore Institute of Technology, Chennai

**Infrastructure:**
- NVIDIA DGX Server provided by Vellore Institute of Technology
- Remote access enabled for distributed development

**Acknowledgments:**
- Flower framework for federated learning orchestration
- TensorFlow and Keras teams
- NVIDIA for GPU computing resources
- VIT for computational infrastructure support

## Code Structure

### Core Files

**`client.py`** - Client-side training logic
- Implements `FlowerClient` extending `NumPyClient`
- Handles local model training with callbacks
- Manages model checkpointing and weight updates
- Returns updated weights to server after training

**`server.py`** - Server-side orchestration
- Defines FedAvg strategy with custom configurations
- Implements tiered learning rate decay
- Aggregates client weights and evaluates global model
- Manages federated training rounds

**`task.py`** - Data and model utilities
- Loads pretrained model architecture and weights
- Implements data partitioning with IID strategy
- Preprocessing pipelines for vision and audio
- TensorFlow dataset creation with caching/prefetching

**`pyproject.toml`** - Configuration management
- Defines federated learning parameters
- Specifies dependencies and versions
- Configures client resources (CPU, GPU allocation)

## 🔧 Technical Details

### Model Loading (task.py)
```python
# Load architecture from JSON
with open("./models/model-mobilenetv3.json", "r") as json_file:
    json_model = json_file.read()
model = model_from_json(json_model)

# Load pretrained weights
model.load_weights("./models/model-mobilenetv3.h5")

# Compile with optimizer
model.compile(optimizer=Adam(lr=0.001), 
              loss="sparse_categorical_crossentropy",
              metrics=["accuracy"])
```

### Data Partitioning (task.py)
```python
# IID partitioning across clients
partitioner = IidPartitioner(num_partitions=num_partitions)
partition = partitioner.load_partition(partition_id)

# Local 80-20 split
partition_split = partition.train_test_split(test_size=0.25)
```

### FedAvg Aggregation (server.py)
```python
strategy = FedAvg(
    fraction_fit=1.0,              # All clients participate
    fraction_evaluate=1.0,
    min_available_clients=2,
    initial_parameters=parameters,
    on_fit_config_fn=on_fit_config,           # LR decay
    evaluate_fn=get_evaluate_fn(test_ds),     # Central evaluation
    fit_metrics_aggregation_fn=fit_aggregation  # Aggregate training metrics
)
```

## Performance Analysis

### Why Audio Model Outperformed Vision Model

**Audio Model Success (87.65%):**
- Spectrograms may have more discriminative patterns
- CNN architecture well-suited for time-frequency representations
- Potentially more consistent preprocessing pipeline
- Smaller, more focused feature space

**Vision Model Challenges (69.92%):**
- Complex visual variability (lighting, angles, occlusion)
- MobileNetV3 may need fine-tuning for camera trap images
- Preprocessing pipeline possibly suboptimal
- Requires more sophisticated augmentation strategies

### Training Dynamics

Both models exhibited:
- **Rapid early learning**: Steepest improvements in first 10 rounds
- **Gradual refinement**: Slower progress in later rounds
- **Aggregation fluctuations**: Temporary loss increases during weight averaging
- **Resilient accuracy**: Maintained upward trend despite loss oscillations

## Debugging & Monitoring

### Tracking Training Progress

The framework logs key metrics per round:
- **Server logs**: Centralized accuracy, aggregated loss
- **Client logs**: Local training/validation accuracy, best model checkpoints
- **Saved models**: Per-client best models for each round

### Common Issues

**Memory errors**: Reduce batch size or number of concurrent clients
**Slow convergence**: Adjust learning rate schedule or increase local epochs
**High overfitting gap**: Consider non-IID partitioning or model regularization

## Datasets

Vision: https://lila.science/datasets/wcscameratraps/ (WCS CAMERA TRAPS - CONTAINS A LOT OF IMAGES FOR THE PURPOSES OF THE EXPERIMENT WE TOOK 62.5k images divided between 82 classes)
Audio: https://www.kaggle.com/datasets/irmiot22/fsc22-dataset ( for the purposes of the experiment was cleaned, converted to spectrograms and augmented - 18.02K images)

Modified and Cleaned datasets are private but if there is requirement do contact

## License

GNU General Public License v3.0

## Contact

Email ID: girish.kulathumani@gmail.com

---

**Note**: This repository represents a time-constrained exploration (Jan-May 2025) with promising initial results. The audio model demonstrates competitive performance (87.65%), while the vision model shows room for improvement (69.92%). The codebase is functional but would benefit from further experimentation with models, strategies, and preprocessing techniques before production deployment.

**Research Contribution**: Demonstrates that federated aggregation can extract generalizable patterns from overfitted local models, achieving privacy-preserved learning for sensitive biodiversity data.
