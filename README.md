# Federated Learning for Biodiversity Monitoring

My undergraduate final-year project (B.Tech CSE, VIT Chennai, January–May 2025). It trains small wildlife classifiers with federated learning, using [Flower](https://github.com/adap/flower) and TensorFlow, on two kinds of data: camera-trap photos and spectrograms of forest sounds. All experiments ran as Flower simulations on an NVIDIA DGX server (8× Tesla V100-32GB) provided by VIT.

> **Status, December 2026.** I reviewed this project after graduating and found that the original README overstated its results. This version replaces it with what the experiment logs actually support. It also lists the problems I found, including data leakage in both the client metric and the test splits. The run-by-run reconstruction behind every number here is in [docs/LEDGER.md](docs/LEDGER.md).

## What the project does

Each experiment simulates several clients (3–6), each holding a slice of one dataset:

1. The server sends the current global model to every client.
2. Each client trains it on its own data for several local epochs. Clients use early stopping and keep their best checkpoint.
3. The server averages the clients' weights (FedAvg, or a variant) into a new global model.
4. The server evaluates that global model on a held-out test set.

This repeats for 1–40 rounds. The camera-trap models are MobileNetV3-Small–based classifiers (82 classes in the final version), loaded from `models/`. The audio models are small CNNs (27 classes) designed in the notebooks. Their weight files are not in the repository.

## What this repository shows, and what it doesn't

**It shows:**

- A working federated pipeline in Flower 1.15 and TensorFlow 2.14: Ray-based multi-GPU simulation, per-round server-side evaluation, a round-based learning-rate schedule, and checkpointing with early stopping on each client.
- Two complete data pipelines:
  - *Camera traps:* download from the WCS Camera Traps dataset, label cleaning, bounding-box crops, class balancing and resizing.
  - *Audio:* FSC22 cleaning, spectrogram conversion and train/test splitting.
- 24 logged federated runs from March–May 2025, reconstructed in [docs/LEDGER.md](docs/LEDGER.md). They include the FedAvg, FedAvgM and (attempted) FedProx strategies, four camera-trap dataset versions and two audio dataset versions.

**It does not show:**

- That FedAvg "regularizes" overfitted client models. The original README claimed this from the gap between client-side and server-side accuracy. That gap comes from how the client metric was computed (see [Known issues](#known-issues)), so the claim is withdrawn.
- That any strategy beat another. Each comparison is a single run, and the FedProx run probably wasn't FedProx (see below).
- How well the models generalize to new recordings or new camera locations. The test splits were not built to measure that.

## Results

All figures are the accuracy of the aggregated global model on the server's held-out test split, at the last round. The test-set sizes are recovered exactly from the logs. Totals assume the 80/20 split used by the dataset scripts.

| Data | Test set (total) | Strategy | Clients | Rounds | Accuracy | Log | Caveat |
|---|---|---|---|---|---|---|---|
| FSC22 audio spectrograms, 27 classes | 1,215 (~6.1k) | FedAvg | 3 | 20 | 87.65% | [`outputtestasnf1.log`](output_logs/outputtestasnf1.log) | Inflated: augmented copies of the same recording appear in both train and test |
| FSC22 audio spectrograms, larger augmented set | 3,645 (18,225) | FedAvg, SqueezeNet model | 4 | 30 | 30.8% | [`squeezenetaudio1.log`](output_logs/squeezenetaudio1.log) | Different model from the run above; same leak, verified on this dataset |
| Camera traps | 2,769 (~13.8k) | FedAvg | 3 | 30 | 69.92% | [`outputtestvsnf2.log`](output_logs/outputtestvsnf2.log) | Probably inflated by burst frames on both sides of the split |
| Camera traps (same data and start) | 2,769 (~13.8k) | "FedProx" | 3 | 30 | 70.53% | [`outputtestvsnfprox3.log`](output_logs/outputtestvsnfprox3.log) | Probably FedAvg in practice; single run |
| Camera traps | 9,960 (~50k) | FedAvg | 6 | 40 | 56.2% | [`visionnewdataset3.log`](output_logs/visionnewdataset3.log) | |
| Camera traps, final dataset version | 13,500 (67,487) | FedAvg | 4 | 8 | 60.1% | [`newvision.log`](output_logs/newvision.log) | Short run, never extended; burst leak evident in this dataset |

The larger camera-trap sets scored lower than the ~13.8k set. They are harder and closer to the real task, so their numbers are probably the more representative ones, although they share the split problem in issue 3.

### Corrections to the previous README

| Previously claimed | What the logs show |
|---|---|
| Audio: 87.65% on 18,200 samples | The 87.65% run used the ~6,075-sample set. The only run on the 18.2k set reached 30.8%. |
| Vision: 69.92% on 50,000 images | The 69.92% run used a ~13.8k-image set. Runs on the ~50k set reached about 56%. |
| "Distributed accuracy" of 94.96% (audio) and 93.82% (vision), described as overfitted local models | It measures the *global* model on client validation data that leaks into training (see below). It is not a valid metric and is no longer reported. |
| 5 clients | Both headline runs used 3 clients. |
| Tiered learning-rate decay in the headline runs | Not recorded in either log. It first appears in a log on 28 March, after both. |
| Only FedAvg tested | FedAvgM (`server_momentum=0.75`) and an attempted FedProx were also run. |
| Models under 2 MB | The weight files in `models/` are 3.2–4.8 MB. |

## Known issues

1. **The client-side accuracy metric leaks.** Each client re-splits its data into train and validation every round with no fixed seed, because Flower rebuilds clients each round and `train_test_split` is unseeded. Data that was validation in one round becomes training data in the next. The logs show the expected signature: client accuracy starts close to test accuracy and pulls ahead by 20+ points over 10–15 rounds.
2. **The audio test split leaks.** [`directoryconvaudio.py`](essential_scripts/dataset_conv_scripts/directoryconvaudio.py) splits individual spectrograms at random. The datasets hold several augmented spectrograms per original FSC22 clip (3 per clip in the ~6.1k set, 9 in the ~18.2k set), so variants of the same recording land on both sides. On the surviving 18.2k set I checked: every one of the 1,761 clips in the test split also has spectrograms in train. The fix is to split by original clip ID.
3. **The camera-trap test split leaks, almost certainly.** Images were split at random. Exact duplicates were removed, but camera traps capture bursts of near-identical frames. In the surviving 67.5k set, 62% of test images have a same-class frame with the next or previous file number in train. That is a filename proxy for bursts; the WCS sequence metadata would confirm it. The fix is to split by sequence or camera location.
4. **Configurations weren't recorded.** I changed models, strategies and hyperparameters in place between runs, and the logs don't store them. Strategy and model per run are inferred from git history and log names where possible. Every result is a single run with one seed.
5. **No baselines.** There is no centralized-training baseline and no local-only baseline, so these results can't say how much federation costs or gains.
6. **Unexplained divergence.** One audio run ([`sample3.log`](output_logs/sample3.log)) hit NaN loss for 21 rounds and then recovered, which plain weight averaging can't do. The cause is unknown.
7. **Code state:**
   - The three apps are near-copies of each other.
   - Dataset paths are hard-coded to the DGX (`/workspace/axolotl/flowerproject/...`).
   - The datasets load at import time.
   - `fedproxapp` is unfinished, and its `FedProx` server never had the client-side proximal term, so it reduces to FedAvg ([details](fedproxapp/README.md)).
   - The audio model files are not in the repository.

## Repository layout

```text
firstapp/                 First Flower app (camera traps, FedAvg); template for the others
visionapp/                Final camera-trap app: firstapp + OpenCV day/night preprocessing
fedproxapp/               Unfinished FedProx attempt (see its README)
models/                   Model architectures (.json) and initial weights (.h5) for the vision apps
model-bwvn.weights.h5     Global weights saved by the last run executed; which run is not recorded
output_logs/              Raw logs of the federated runs (see docs/LEDGER.md)
docs/LEDGER.md            Reconstruction of every run: data, setup, results, caveats
essential_scripts/
  dataset_conv_scripts/   Dataset download, cleaning, augmentation, spectrogram conversion, splitting
  ipynb_files/            Notebooks used to design and test the models
  fsctrainingnew.ipynb    Centralized training notebook for the audio CNN
  file_copies/            Earlier versions of task/server/client files, kept as a record
  client_app.py, server_app.py   Working copies of the app files
  setup_nccl.sh           NCCL / XLA environment variables used on the DGX
```

## Running the code

The code targets the original environment: Linux, Python 3.10, CUDA 11.8 and GPUs. `requirements.txt` is a full freeze of that environment, including CUDA-specific PyTorch builds that the apps don't use. The core dependencies are listed in each app's `pyproject.toml`.

```bash
pip install -r requirements.txt
# run from the repository root so ./models/ resolves
flwr run visionapp                    # default federation: gpu-simulation (1 GPU per client)
flwr run visionapp local-simulation   # CPU fallback
```

Before running, point the hard-coded `data_dir` paths in the app's `task.py` and `server_app.py` at a local copy of the data in Hugging Face `imagefolder` layout (`train/<class>/`, `test/<class>/`). Run settings (rounds, local epochs, batch size, clients and GPU share per client) are in each app's `pyproject.toml`.

## Datasets

- **Camera traps:** [WCS Camera Traps](https://lila.science/datasets/wcscameratraps/) on LILA BC. Subsets were curated with the scripts in `essential_scripts/dataset_conv_scripts/`.
- **Audio:** [FSC22](https://www.kaggle.com/datasets/irmiot22/fsc22-dataset), forest sound clips in 27 classes. Cleaned, augmented and converted to spectrograms.

The processed versions are not public. Contact me if you need them for research.

## Audio re-run (December 2026)

I re-ran the audio experiment with a leak-free protocol in [`rerun/`](rerun/), in PyTorch with Flower 1.46. The split groups clips by source recording, client partitions are fixed, there are centralized and local-only baselines, 3 seeds per setup, and the hypotheses were written down before running ([`rerun/HYPOTHESES.md`](rerun/HYPOTHESES.md)).

| Setup (ImageNet MobileNetV3-Small, 27 classes) | Test accuracy, mean ± std over 3 seeds |
|---|---|
| Centralized | 53.5 ± 4.2% |
| FedAvg, 3 clients | 54.5 ± 0.6% |
| Local-only (each client alone) | 46.3 ± 2.0% |
| Centralized, but split by clip instead of source recording | 72.8 ± 2.2% |

- The honest accuracy for this kind of model is about **54%**, not 87.65%.
- FedAvg matched centralized training and beat training alone by about 8 points.
- Letting clips cut from the same recording cross the split inflates accuracy by about 19 points. Leakage, not the choice of algorithm, was the largest effect in this project.

Details, caveats and the next stage are in [`rerun/README.md`](rerun/README.md).

## AI assistance

I used AI assistants throughout this project, for learning the Flower and TensorFlow APIs, debugging and drafting code. The design, experiments and dataset work were done by our team. The December 2026 review, including the log analysis in [docs/LEDGER.md](docs/LEDGER.md) and this README, was done with help from Claude.

## Team and acknowledgments

A three-person team at Vellore Institute of Technology, Chennai, January–May 2025. I led the technical implementation.

Thanks to VIT for access to the NVIDIA DGX server, to the [Flower](https://flower.ai/) team for the framework, and to the maintainers of the WCS Camera Traps and FSC22 datasets.

## License

GNU General Public License v3.0. See [LICENSE](LICENSE).

## Contact

<girish.kulathumani@gmail.com>
