# Stage 1: hypotheses, written before the full runs

Written 10 December 2026, before any full-length Stage 1 run. Only short smoke and timing tests (2 rounds) had been run at this point.

## Fixed protocol

- Data: FSC22 spectrograms (`spectro_dataset_resized`), 2,025 clips × 9 spectrograms, 27 classes.
- Split: `StratifiedGroupKFold` grouped by **source recording** (Freesound ID parsed from FSC22's "Source File Name"). Test ≈ 20% (411 clips), validation ≈ 11% (231 clips), training 1,383 clips dealt to 3 clients by source group. Split seed 0, fixed for every run.
- Model: ImageNet-pretrained MobileNetV3-Small, new 27-class head, colour-mapped RGB JPEG input at 224×224.
- Training: Adam, lr 1e-3, batch 64, 20 rounds/epochs, 1 local epoch per FedAvg round, 3 clients, full participation, BatchNorm statistics averaged with the weights.
- No hyperparameter tuning in Stage 1. Validation is logged, never used for selection.
- **Primary metric:** global-model accuracy on the 411 un-augmented test originals after the final round (`test_acc_original`).
- Seeds 0, 1, 2 for every setup. Each seed sets head initialization and data order; the split is fixed.
- Effects are reported as mean paired per-seed differences with 95% t-intervals (2 df, t = 4.30). With 3 seeds, only differences of roughly 5 pp or more are likely to be detectable.

## Hypotheses

1. **Sibling-recording leakage.** The same centralized model scores higher on the clip-level split (166 of 405 test clips have a sibling from the same recording in training) than on the source-grouped split. The test sets differ, so this is a measurement of inflation, not a paired test.
2. **FedAvg ≈ centralized under IID.** With 3 IID clients, full participation and a pretrained backbone, FedAvg ends within 5 pp of centralized training.
3. **Federation helps.** FedAvg beats local-only training (each client alone on a third of the data) by more than 5 pp.

## Expectations (not tests)

- Source-grouped centralized accuracy somewhere around 65–85%. The research report's low-to-mid-80s estimate assumes an AudioSet-pretrained model on log-mels; an ImageNet model on colour-mapped JPEGs should do worse.
- Any source-grouped result above about 90% triggers a leakage audit before it is reported.
- The original 87.65% came from a per-spectrogram split and is not comparable to anything here.

---

## Outcome (added 10 December 2026, after the runs; nothing above was changed)

All 12 runs completed (3 seeds × 4 configurations, 2 h 50 min on an M4 MacBook Air). Final-round test accuracy on the 411 originals, mean ± std over seeds:

| Configuration | Test accuracy |
|---|---|
| Centralized, source-grouped split | 53.5 ± 4.2% |
| FedAvg, source-grouped split | 54.5 ± 0.6% |
| Local-only, source-grouped split | 46.3 ± 2.0% |
| Centralized, clip-level split | 72.8 ± 2.2% |

1. **Supported.** The clip-level split scored 19.3 pp higher (95% CI +7.8 to +30.9). That is far larger than the ~7 pp the one published FSC22 comparison found for an AST model.
2. **Not rejected, not confirmed.** FedAvg − centralized = +1.0 pp, but the 95% CI (−11.1 to +13.0) is too wide to show the gap is under 5 pp. Centralized training varied much more across seeds (std 4.2) than FedAvg (0.6).
3. **Partly supported.** FedAvg beat local-only by 8.2 pp (95% CI +2.2 to +14.3): a real difference, but the interval does not exclude gains below 5 pp.

Expectation missed: source-grouped centralized accuracy (53.5%) fell below the expected 65–85% range.

Things noticed after the fact (not hypotheses):
- Every configuration plateaued by round 4–6 while training loss fell to ~0.02 and test loss rose, so the models memorise the training set and 20 rounds was more than needed.
- On the source-grouped split, validation accuracy ran ~10 pp above test in every run. Test and validation have similar make-up, but validation covers only 155 distinct source recordings (test: 283), so it is a noisy estimate. The split was fixed across seeds, so the reported std excludes split-to-split variation.
