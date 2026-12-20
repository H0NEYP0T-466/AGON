# AGON / Velocity results

Training seed 466 · Kaggle · Tesla T4 · 2,000,000 transitions per model · greedy evaluation.

## Final checkpoint

| Model | Circuit | Lap finishes | 95% interval | Mean return | Steps per finish |
|---|---|---:|---:|---:|---:|
| RNN | standard | 100/100 | 96.3–100.0% | 55.13 | 145.11 |
| RNN | hard | 85/100 | 76.7–90.7% | 50.95 | 151.75 |
| LSTM | standard | 100/100 | 96.3–100.0% | 56.11 | 147.67 |
| LSTM | hard | 77/100 | 67.8–84.2% | 46.62 | 154.01 |
| Transformer | standard | 100/100 | 96.3–100.0% | 56.67 | 148.18 |
| Transformer | hard | 98/100 | 93.0–99.5% | 55.76 | 156.62 |
| MLP | standard | 100/100 | 96.3–100.0% | 55.24 | 178.64 |
| MLP | hard | 92/100 | 85.0–95.9% | 54.42 | 156.8 |

Wilson intervals describe variation across test tracks for each fixed policy. Each archive contains one training seed. These intervals do not measure variation between training runs. Only successful laps contribute to the last column.

## Learning and compute

| Model | Parameters | Seconds | Steps/s | First 90% validation | CPU forward (µs) |
|---|---:|---:|---:|---:|---:|
| RNN | 22,648 | 92.48 | 21627.42 | 100000 | 198.18 |
| LSTM | 18,968 | 87.24 | 22924.88 | 100000 | 244.0 |
| Transformer | 17,640 | 102.01 | 19605.67 | 100000 | 774.94 |
| MLP | 22,648 | 76.96 | 25986.7 | 100000 | 158.78 |

Training times end at the last optimizer update and include earlier validation. CPU inference uses the local x86_64 machine, PyTorch 2.14.1+cpu, one thread, batch size one, 20 warmups and the median of 300 forward passes. The validation threshold is the first saved checkpoint reaching at least 90% on 32 circuits.

## Does recent history matter?

Greedy evaluation on 100 additional hard tracks (470000–470099). Reset replaces all eight observations by the current observation at every decision. This perturbs the input distribution. A decrease shows sensitivity to that perturbation. The MLP provides a sanity check.

| Model | Normal | History reset | Difference (pp) |
|---|---:|---:|---:|
| RNN | 85% | 45% | +40 |
| LSTM | 80% | 61% | +19 |
| Transformer | 98% | 98% | +0 |
| MLP | 86% | 86% | +0 |

## Slide material

Use the archive’s trajectories figure for the live example, validation for learning speed, benchmark for unseen-track outcomes and history.png here for the memory check. Training rewards include stochastic exploration. The evaluation tables use greedy decisions. Report the seed and evaluation split on every results slide.
