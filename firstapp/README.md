# firstapp

The first Flower app in this project, later used as the template for the others. It trains the MobileNetV3-based camera-trap classifier in `models/model-mobilenetv3.*` with FedAvg and evaluates the aggregated model on the server after every round.

Its current code points at the latest camera-trap set (`vision_final`) and uses plain resize-and-normalize preprocessing. `visionapp` is the same app with OpenCV preprocessing added.

```bash
# from the repository root, so ./models/ resolves
flwr run firstapp                    # default federation: gpu-simulation (1 GPU per client)
flwr run firstapp local-simulation   # CPU, 3 clients
```

The dataset path is hard-coded in `firstapp/task.py` and `firstapp/server_app.py` (`/workspace/axolotl/flowerproject/...` on the original DGX). See the main [README](../README.md) for the caveats that apply to all three apps.
