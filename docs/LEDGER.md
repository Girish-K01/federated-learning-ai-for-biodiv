# Experiment ledger

A reconstruction of every federated run recorded in [`output_logs/`](../output_logs/), what each one tells us, and where the README's claims came from. Built from the logs (March–May 2025 runs on the VIT DGX, 8× Tesla V100-32GB) and, where noted, the git history. Anything neither records is marked as unknown rather than guessed.

## How this was reconstructed

The logs never print the strategy, model, local epochs or batch size. Three things they do print turn out to be enough to group and identify runs:

- **Test-set size.** The server's `cen_accuracy` is always *(correct predictions) / (test-set size)*, so the decimals of the per-round accuracies pin down the exact size of the test set each run used. A different test-set size means a different dataset.
- **Round-0 fingerprint.** Before round 1, the server evaluates the initial global model. That value depends only on the initial weights and the test set, so two runs with an identical round-0 accuracy started from the same model on the same data.
- **Log name and git history.** Suffixes such as `prox` and `avgm` hint at the strategy. Where the commit that added a log also shows the server code, that is noted.

Column key for the tables below:

- **Test acc**: server-side accuracy of the aggregated global model on the held-out test split, at the last completed round. This is the number the README calls "centralized accuracy".
- **Best**: highest test accuracy in any round, and the round it happened.
- **Client acc**: the README's "distributed accuracy": the weighted average of each client evaluating the *global* model on its own local validation split. See [Known problems with the numbers](#known-problems-with-the-numbers) before using it.
- **Fingerprint**: the round-0 test accuracy, truncated.

## Datasets the logs actually used

Totals assume the 80/20 train/test split used by the dataset scripts.

| Test set | Approx. total | Modality | Runs | Likely source |
|---|---|---|---|---|
| 3,763 | ~18.8k | Vision (probable) | 8 runs, 19–24 Mar | early camera-trap set (`dataset_flower`?) |
| 1,215 | ~6,075 | Audio | 3 runs, 20–27 Mar | `specto_dataset`: 3 spectrograms per FSC22 clip |
| 3,645 | 18,225 (verified) | Audio | 1 run, 28 Mar | `spectro_dataset_resized`, still on disk: 2,025 FSC22 clips × 9 spectrograms |
| 2,769 | ~13.8k | Vision | 6 runs, 24–26 Mar | camera-trap set used for the README headline |
| 9,960 | ~49.8k | Vision | 3 runs, 1–2 Apr | the "~50,000 images" set |
| 13,500 | 67,487 (verified) | Vision | 2 runs, 2 May | `vision_final`, still on disk: 53,987 train + 13,500 test, 82 classes |

The two audio sizes are exact multiples of FSC22's 2,025 original clips (2,025 × 3 = 6,075 and 2,025 × 9 = 18,225). The 18,225 set survives and confirms this. Its filenames are `<fsc22class>_<clipid><suffix>.jpg`, and every one of the 2,025 clips has exactly 9 spectrograms: the original plus 8 speed/pitch variants (`faster`, `slower`, `higher`, `lower` and their four combinations). The augmentation was done *before* the random train/test split. The ~6,075 set and the ~13.8k vision set are no longer available, so their contents are inferred.

## Runs, grouped by phase

### Phase 1: early vision, 19–24 Mar (test set 3,763)

| Log | Date | Rounds | Clients | Time | Test acc | Best | Client acc | Fingerprint | Notes |
|---|---|---|---|---|---|---|---|---|---|
| `output.log` | 19 Mar | 1/1 | 4 | 2 min | 6.9% | — | 6.9% | 0.00425 | smoke test |
| `output1.log` | 20 Mar | 8/8 | 4 | 49 min | 48.0% | 49.4% @7 | 48.0% | 0.00425 | same start as `output.log` |
| `output2.log` | 20 Mar | 8/8 | 3 | 37 min | 68.0% | 68.0% @8 | 87.3% | 0.00133 | new initial model |
| `output4v.log` | 20 Mar | 20/20 | 3 | 2.4 h | 65.3% | 70.5% @7 | 90.7% | 0.00133 | peaked at round 7, then drifted down |
| `outputtest.log` | 21 Mar | 15/15 | 3 | 26 min | 58.9% | 60.0% @11 | 70.2% | 0.00266 | |
| `outputtest1.log` | 21 Mar | 15/15 | 5 | 24 min | 44.3% | 44.5% @14 | 54.1% | 0.00266 | same start as `outputtest`, 5 clients instead of 3 |
| `outputtest2.log` | 21 Mar | 20/20 | 3 | 38 min | 72.0% | 72.0% @19 | 96.1% | 0.00159 | 9 client failures (Ray actors killed by SIGTERM), run still finished |
| `outputtest3.log` | 24 Mar | 20/20 | 3 | 39 min | 65.7% | 66.3% @19 | 83.9% | 0.00478 | |

Five different initial models in four days: this was model iteration, not a controlled comparison.

### Phase 2: audio, 20–28 Mar

| Log | Date | Rounds | Clients | Time | Test set | Test acc | Best | Client acc | Fingerprint | Notes |
|---|---|---|---|---|---|---|---|---|---|---|
| `output3a.log` | 20 Mar | 8/8 | 5 | 2.7 h | 1,215 | 58.3% | 58.3% @8 | 59.9% | 0.04527 | earlier audio model |
| `outputtestasnf1.log` | 24 Mar | 20/20 | 3 | 83 min | 1,215 | **87.65%** | 88.2% @19 | **94.96%** | 0.04115 | **README audio headline.** `outputtestasnf1 copy.log` is byte-identical |
| `sample3.log` | 27 Mar | 30/30 | 3 | 5.1 h | 1,215 | 86.0% | 87.6% @29 | 94.8% | 0.04115 | same start as the headline run; loss was NaN and accuracy stuck at 2.8% (one class) for rounds 4–24, then jumped to 85.9% at round 25 |
| `squeezenetaudio1.log` | 28 Mar | 30/30 | 4 | 7.3 h | 3,645 | 30.8% | 36.3% @29 | 32.1% | 0.05734 | the only run on the 18k-sample audio set; SqueezeNet by name; only audio run that logs the tiered LR (0.001 → 0.0005 → 0.00025) |

### Phase 3: vision strategy runs, 24–26 Mar (test set 2,769)

| Log | Date | Rounds | Clients | Time | Test acc | Best | Client acc | Fingerprint | Notes |
|---|---|---|---|---|---|---|---|---|---|
| `outputtestsnf1.log` | 24 Mar | 20/20 | 3 | 63 min | 70.35% | 70.8% @17 | 95.5% | 0.00867 | `outputtestsnf1 copy.log` is byte-identical |
| `outputtestvsnf1.log` | 24 Mar | 10/30 | 3 | 86 min+ | 63.4% | 63.4% @10 | — | 0.00867 | log stops at round 11, never finished |
| `outputtestvsnf2.log` | 25 Mar | 30/30 | 3 | 4.6 h | **69.92%** | 72.4% @25 | **93.82%** | 0.00867 | **README vision headline** |
| `outputtestvsnfprox3.log` | 25 Mar | 30/30 | 3 | 4.2 h | 70.53% | 71.1% @27 | 95.7% | 0.00867 | "FedProx" server, but without the client-side proximal term, so probably FedAvg in practice; same start and test set as `vsnf2` |
| `outputtestvsnfavgm1.log` | 26 Mar | 10/10 | 3 | 60 min | 67.1% | 67.1% @10 | 90.8% | 0.00397 | FedAvgM (`server_momentum=0.75`, confirmed in git history); **different initial model** from the runs above |
| `outputtestvsnfavgm2.log` | 26 Mar | 19/30 | 3 | 1.9 h+ | 69.92% | 69.92% @19 | — | 0.00397 | ends with `Aborted.` in round 20; one NaN round (round 4) then recovered; test loss rose from 2.4 to 4.0 while accuracy rose |

`vsnfavgm2` and `vsnf2` both end at 69.92% because both got exactly 1,936 of 2,769 test images right. It's a coincidence on a shared test set, not the same run.

### Phase 4: the ~50k-image vision set, 1–2 Apr (test set 9,960)

| Log | Date | Rounds | Clients | Time | Test acc | Best | Client acc | Fingerprint | Notes |
|---|---|---|---|---|---|---|---|---|---|
| `visionnewdataset1.log` | 1 Apr | 20/20 | 5 | 3.6 h | 56.0% | 56.0% @20 | 75.1% | 0.01135 | |
| `visionnewdataset2.log` | 1 Apr | 20/30 | 6 | 3.5 h+ | 50.6% | 50.6% @20 | — | 0.01135 | log stops at round 21, never finished |
| `visionnewdataset3.log` | 2 Apr | 40/40 | 6 | 5.7 h | 56.2% | 56.3% @39 | 81.4% | 0.01135 | doubling the rounds bought 0.2 points |

### Phase 5: latest vision set, 2 May (test set 13,500)

| Log | Date | Rounds | Clients | Time | Test acc | Best | Client acc | Fingerprint | Notes |
|---|---|---|---|---|---|---|---|---|---|
| `newvision.log` | 2 May | 8/8 | 4 | 27 min | 60.1% | 60.1% @8 | 68.8% | 0.01000 | logs LR 0.001 (rounds 1–8, first tier only) |
| `newvision2.log` | 2 May | 5/5 | 5 | 38 min | 44.4% | 44.4% @5 | 50.2% | 0.01348 | different initial model |

## README claims vs. what the logs show

| README says | Logs show |
|---|---|
| Audio: 87.65% on **18,200 samples** | The 87.65% run used the **~6,075-sample** set (test set 1,215). The only run on the 18k set (SqueezeNet) reached 30.8%. |
| Vision: 69.92% on **50,000 images** (elsewhere "62.5k images, 82 classes") | The 69.92% run used a **~13.8k-image** set (test set 2,769). Runs on the ~50k set reached about 56%. |
| **5 clients** | Both headline runs used **3 clients**. |
| Tiered LR decay (0.001 → 0.0005 → 0.00025) | No LR is logged in either headline run. The first log that shows the schedule is from 28 Mar, after both. This doesn't prove the schedule was absent, only that nothing records it. |
| "Only FedAvg tested" | Log names indicate FedProx (`vsnfprox3`) and FedAvgM (`vsnfavgm1/2`) runs. |
| Audio training showed "consistent convergence" | True of the headline run. The same setup run for 30 rounds (`sample3`) diverged to NaN for 21 rounds. |
| 15 local epochs, batch size 64 | Not recorded in any log. |

## Known problems with the numbers

**Client accuracy (the README's "distributed accuracy") is not a generalization measure.**

- It is the *global* model scored on each client's validation split, not local models.
- That split is re-drawn without a seed every round, so earlier rounds' validation samples become later rounds' training samples.
- The logs fit this pattern. In every vision run the gap between client and test accuracy starts near zero and grows for 10–15 rounds before levelling off (`vsnf2`: +4.8 points at round 1, +21.4 at round 10, +23.9 at round 30).
- The size of the gap (7 points audio, about 24 vision) should not be read as an "overfitting gap" or as evidence of regularization.

**Audio test accuracy is inflated (verified on the 18,225 set).**

- [`directoryconvaudio.py`](../essential_scripts/dataset_conv_scripts/directoryconvaudio.py) shuffles individual spectrogram files and splits them 80/20.
- Checked on the surviving 18,225 set: the 3,645 test spectrograms come from 1,761 clips, and **all 1,761 also have spectrograms in train**. No test image comes from an unseen recording.
- The ~6,075 set behind the 87.65% headline is gone, but it came from the same script with 3 spectrograms per clip, so most of its test images should also have a sibling in train.
- The 87.65% therefore partly measures recognizing a known recording, not a new one.

**Vision test accuracy is probably inflated (strong evidence on the 67.5k set).**

- [`newnewcretdata.py`](../essential_scripts/dataset_conv_scripts/newnewcretdata.py) also splits images at random. Its MD5 check removes only exact duplicates.
- Filenames in `vision_final` are flattened WCS paths (`animals/0000/0020.jpg` → `animals_0000_0020.jpg`). Consecutive numbers in the same class are very likely frames from the same camera burst.
- Of the 13,500 test images, 61.6% have a same-class image with an adjacent number (±1) in train, and 82.6% within ±3.
- This is a filename proxy. The WCS metadata (`seq_id`, `location`) would confirm it and allow a proper grouped split.
- The ~13.8k set behind the 69.92% headline is gone, but it was built the same way.

**Strategy comparisons are not conclusive.**

- FedAvg (`vsnf2`, 69.92%) and "FedProx" (`vsnfprox3`, 70.53%) share a starting model and test set, but there is one run each. A 0.6-point difference is within ordinary run-to-run variation.
- The FedProx run was probably FedAvg in practice. Git history (commit `3ed5e93`, 26 Mar) shows a `FedProx(proximal_mu=0.1)` server, but no client code in the repository or its history adds the proximal term to the loss. Flower's FedProx needs that term, and without it the algorithm reduces to FedAvg.
- The FedAvgM runs are confirmed by the same commit: `visionapp`'s server used `FedAvgM(server_momentum=0.75)`. They started from a different initial model, so they can't be compared to the other two.

## Open questions

- **Which code produced which phase?** The logs don't say. The git history is the best source: logs were usually committed alongside the code that produced them (for example, commit `3ed5e93` on 26 Mar adds the `vsnf*`, `prox` and `avgm` logs together with the FedAvgM server). Matching every phase to a commit is not done yet.
- **What models were used?** The logs contain 13 distinct starting points (initial model plus test set), which means at least 8 distinct starting models. Which `models/*.json` each one corresponds to is unknown.
- **Was the vision class count 82 in every phase?** Only the README and `visionmodel.ipynb` (`num_classes=82`) say so.
- **How did `sample3` recover?** NaN weights averaged together stay NaN, yet accuracy jumped to 85.9% at round 25. Something replaced the weights, possibly a checkpoint reloaded from disk; unverified. The NaNs themselves are consistent with float16 overflow under the global `mixed_float16` policy.
- **What happened to the later vision work?** The 13.5k-test-set runs from 2 May are the most recent but also the shortest (5–8 rounds). There's no record of a longer run on that set.
