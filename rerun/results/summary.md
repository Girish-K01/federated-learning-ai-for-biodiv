## Final-round accuracy (%), mean ± std over seeds

| Split | Setup | Seeds | Test, originals (primary) | Test, all 9 variants | Validation, originals | Minutes per run |
|---|---|---|---|---|---|---|
| source | centralized | 3 | 53.5 ± 4.2 | 52.6 ± 4.3 | 63.1 ± 3.7 | 13 |
| source | fedavg | 3 | 54.5 ± 0.6 | 53.8 ± 0.6 | 66.7 ± 3.3 | 15 |
| source | local | 3 | 46.3 ± 2.0 | 44.5 ± 2.4 | 52.7 ± 2.2 | 15 |
| clip | centralized | 3 | 72.8 ± 2.2 | 72.3 ± 1.4 | 74.9 ± 1.6 | 14 |

## Paired differences in test accuracy (originals), percentage points

| Comparison | Seeds | Mean difference | 95% CI |
|---|---|---|---|
| FedAvg − centralized (source split) | 3 | +1.0 | [-11.1, +13.0] |
| FedAvg − local-only (source split) | 3 | +8.2 | [+2.2, +14.3] |
| Clip split − source split (centralized)* | 3 | +19.3 | [+7.8, +30.9] |

*Different test sets, so this measures how much the clip-level split flatters the same model, not a paired effect on one test set.
