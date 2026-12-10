# Leak-free re-run: FSC22 audio

A clean re-run of the audio experiments, done in December 2026 to replace the leaky numbers in the original project (see the [main README](../README.md#known-issues)). Hypotheses were written down before the runs, in [HYPOTHESES.md](HYPOTHESES.md).

## Results (Stage 1)

Final-round accuracy of the global model on 411 held-out clips (one un-augmented spectrogram each), mean ± std over 3 seeds:

| Split | Setup | Test accuracy |
|---|---|---|
| Grouped by source recording (leak-free) | Centralized | 53.5 ± 4.2% |
| Grouped by source recording (leak-free) | **FedAvg, 3 clients** | **54.5 ± 0.6%** |
| Grouped by source recording (leak-free) | Local-only (each client alone) | 46.3 ± 2.0% |
| Grouped by clip only (sibling recordings leak) | Centralized | 72.8 ± 2.2% |

Paired differences, with 95% confidence intervals over seeds:

- **FedAvg vs centralized:** +1.0 pp (−11.1 to +13.0). No detectable difference; the interval is too wide to say more.
- **FedAvg vs local-only:** +8.2 pp (+2.2 to +14.3). Federation clearly beats training alone.
- **Clip split vs source split:** +19.3 pp (+7.8 to +30.9). Letting clips cut from the same recording sit on both sides inflates accuracy by about 19 points.

What this means:

- **The honest number for this model is about 54%**, not the 87.65% in the original README. That figure came from splitting individual spectrograms, which leaks even more than the clip split above.
- **Leakage was the biggest effect in the project.** Fixing it moved accuracy by about 19 points (clip → source) on top of the original per-spectrogram leak. The choice of algorithm barely mattered by comparison.
- **FedAvg matched centralized training** with 3 IID clients and was more stable across seeds. Clients gained about 8 points by federating rather than training alone.
- **The model is the bottleneck.** Every setup plateaued by round 4–6 while training loss fell to ~0.02, so the model memorises the training clips. Published leak-free FSC22 results with stronger models sit around 83–88%.

Caveats:

- One fixed split; the ± values reflect training seeds only, not split-to-split variation.
- On the source split, validation accuracy ran ~10 points above test in every run. Validation covers only 155 distinct source recordings, so treat it as noisy.
- No hyperparameter tuning (by design for Stage 1). Input is colour-mapped RGB JPEG spectrograms with an ImageNet-pretrained backbone.
- 31 source recordings appear under two different class labels in FSC22's own metadata (for example the same file as both "Wood Chopping" and "Axe"). They are kept, grouped, and listed in [`splits/multi_class_sources.json`](splits/multi_class_sources.json).

Per-run results with full configs and per-round curves are in [results/](results/); the table comes from [`summarize.py`](summarize.py).

## What's different from the original runs

| | Original (2025) | Re-run |
|---|---|---|
| Train/test split | Per spectrogram, so augmented copies of a recording were on both sides | Grouped by **source recording** (Freesound ID from FSC22's metadata), so all 9 variants of a clip and all clips cut from one recording stay on one side ([`prepare_audio.py`](prepare_audio.py)) |
| Validation | Client-side split, re-drawn every round | Fixed, grouped validation set, logged only |
| Client data | Re-split at random every round | Fixed partitions by source group |
| Baselines | None | Centralized and local-only on the same test set |
| Seeds | One run each | 3 seeds per setup |
| Model selection | Last round, but configs not recorded | Last round; validation and test never used to pick anything; full config saved with each result |
| Stack | TensorFlow 2.14, Flower 1.15, custom model files | PyTorch, Flower 1.46 (Message API), ImageNet-pretrained MobileNetV3-Small, pinned in `uv.lock` |

## Setup

- **Split:** scikit-learn `StratifiedGroupKFold`. Test is 1 of 5 folds (411 clips), validation 1 of 7 folds of the rest (231 clips), and the remaining 1,383 clips go to 3 clients by source group. A clip-level split built the same way (grouping by clip instead of source) is the leakage comparison; 166 of its 405 test clips have a sibling from the same recording in training.
- **Shared by every setup:** model, optimizer (Adam, lr 1e-3), batch size 64, and compute budget (20 passes over the training data).
  - **centralized**: one model on all training clips (9 spectrograms each).
  - **fedavg**: 3 Flower clients, 1 local epoch per round, FedAvg weighted by examples, BatchNorm statistics averaged with the weights.
  - **local**: each client trains alone on its shard; the number is the mean over the 3 clients.
- **Metrics:** primary is accuracy on the un-augmented original of each test clip. Accuracy over all 9 variants is also logged.

## Running

Needs [uv](https://docs.astral.sh/uv/), the `spectro_dataset_resized` folder and FSC22's metadata CSV.

```bash
cd rerun
export UV_PROJECT_ENVIRONMENT=~/.venvs/fl-biodiv-rerun   # Ray can't start workers from a path with spaces
uv sync
uv run python prepare_audio.py --data /path/to/spectro_dataset_resized \
    --metadata "/path/to/Metadata V1.0 FSC22.csv"                        # ~10 s, writes cache/audio (2.7 GB)
./run_all.sh                                                              # 12 runs, ~3 h; resumable
```

Results land in `results/<split>_<setup>_seed<seed>.json`, and `summarize.py` writes `results/summary.md`.

On an M4 MacBook Air (Apple GPU via PyTorch MPS), a centralized run takes about 13 minutes and a FedAvg or local-only run about 15. MPS training is not bit-for-bit deterministic, so re-running a seed gives close but not identical numbers.

## Next (Stage 2)

Planned from an AI-assisted literature review of design choices (not committed): re-extract log-mel spectrograms from FSC22's raw audio, compare an AudioSet-pretrained EfficientAT `mn04_as` (about 1.45 MB in fp16) against this baseline, tune on validation only, then compare FedAvg, FedAvgM and FedAdam under label-skewed (Dirichlet) client partitions.
