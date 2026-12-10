# visionapp

The camera-trap app in its final state (May 2025). It is `firstapp` plus OpenCV preprocessing meant to help with night-time infrared images: CLAHE contrast equalization and non-local-means denoising, applied per image before MobileNetV3 normalization (`preprocess_camera_trap_image` in `visionapp/task.py`).

- Model: `models/model-mobilenetv3.*`, 82 output classes
- Strategy: FedAvg, all clients every round, server-side evaluation of the aggregated model each round
- Learning rate: 0.001 for rounds 1–9, 0.0005 for rounds 10–19, 0.00025 from round 20
- Client checkpoints: `./runtime_models/runtime_model_saves_vision/`

```bash
# from the repository root, so ./models/ resolves
flwr run visionapp                    # default federation: gpu-simulation, 5 clients
flwr run visionapp local-simulation   # CPU, 3 clients
```

The denoising step runs through `tf.py_function` and is slow, and the client rebuilds its dataset every round. The dataset path is hard-coded in `visionapp/task.py` and `visionapp/server_app.py`. See the main [README](../README.md) for known issues, in particular how the client-side "accuracy" metric is computed.
