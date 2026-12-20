# AGON / Velocity results

Training seed 467 · Kaggle · CPU · 2,000,000 transitions per model · greedy evaluation.

## Final checkpoint

| Model | Circuit | Lap finishes | 95% interval | Mean return | Steps per finish |
|---|---|---:|---:|---:|---:|
| RNN | standard | 100/100 | 96.3–100.0% | 56.06 | 145.82 |
| RNN | hard | 99/100 | 94.5–99.8% | 55.30 | 152.67 |
| LSTM | standard | 100/100 | 96.3–100.0% | 56.16 | 146.91 |
| LSTM | hard | 97/100 | 91.5–99.0% | 54.82 | 153.71 |
| Transformer | standard | 100/100 | 96.3–100.0% | 56.26 | 146.35 |
| Transformer | hard | 99/100 | 94.5–99.8% | 56.16 | 154.24 |
| MLP | standard | 100/100 | 96.3–100.0% | 56.33 | 148.15 |
| MLP | hard | 97/100 | 91.5–99.0% | 54.60 | 153.72 |

Wilson intervals describe variation across test tracks for each fixed policy. Each archive contains one training seed. These intervals do not measure variation between training runs. Only successful laps contribute to the last column.

## Learning and compute

| Model | Parameters | Seconds | Steps/s | First 90% validation | CPU forward (µs) |
|---|---:|---:|---:|---:|---:|
| RNN | 22,648 | 435.93 | 4587.94 | 100000 | 330.18 |
| LSTM | 18,968 | 533.46 | 3749.08 | 100000 | 482.9 |
| Transformer | 17,640 | 424.2 | 4714.76 | 100000 | 1497.55 |
| MLP | 22,648 | 186.18 | 10742.19 | 100000 | 339.81 |

Training times end at the last optimizer update and include earlier validation. CPU inference uses the local x86_64 machine, PyTorch 2.14.1+cpu, one thread, batch size one, 20 warmups and the median of 300 forward passes. The validation threshold is the first saved checkpoint reaching at least 90% on 32 circuits.

## Does recent history matter?

Greedy evaluation on 100 additional hard tracks (470000–470099). Reset replaces all eight observations by the current observation at every decision. This perturbs the input distribution. A decrease shows sensitivity to that perturbation. The MLP provides a sanity check.

| Model | Normal | History reset | Difference (pp) |
|---|---:|---:|---:|
| RNN | 97% | 95% | +2 |
| LSTM | 97% | 96% | +1 |
| Transformer | 100% | 97% | +3 |
| MLP | 97% | 97% | +0 |

## Slide material

Use the archive’s trajectories figure for the live example, validation for learning speed, benchmark for unseen-track outcomes and history.png here for the memory check. Training rewards include stochastic exploration. The evaluation tables use greedy decisions. Report the seed and evaluation split on every results slide.
