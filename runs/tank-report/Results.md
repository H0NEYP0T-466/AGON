# Tank Arena results

Training seed 470 on Tesla T4. Each model trained for 4,000,000 steps across both modes. The four training loops took 406.0 seconds combined including checkpoint validation. This excludes the final benchmark, packaging and queue time.

## Final policies against the moving tank

Every entry is a count of successful rounds out of 100. Survival requires staying alive for all 180 ticks. Battle requires a win, so timeout draws count as failures.

### Kaggle evaluation on seeds 410000–410099

| Policy | Survival | Hard survival | Battle | Hard battle |
|---|---:|---:|---:|---:|
| RNN | 0 | 0 | 92 | 63 |
| LSTM | 1 | 0 | 87 | 78 |
| Transformer | 9 | 2 | 93 | 74 |
| MLP | 2 | 0 | 90 | 52 |

### Fresh local check on seeds 480000–480099

| Policy | Survival | Hard survival | Battle | Hard battle |
|---|---:|---:|---:|---:|
| RNN | 0 | 0 | 86 | 62 |
| LSTM | 6 | 0 | 90 | 78 |
| Transformer | 4 | 3 | 88 | 78 |
| MLP | 4 | 0 | 94 | 44 |

## Did approaching and predicting work?

In each pair the same final weights face the same 100 standard layouts. Predicted projects the learned motion estimate forward. Current points the turret at the present target. The policies may choose different later actions as their observations change. A direct win requires a shot without bounces. A close win also requires firing within 165 units. Reach counts rounds in which the opponents came within 165 units. Initial range is at least 280. The closest column averages per-match minimum distance.

| Policy | Target | Reach | Closest | Shots | Hit % | Direct wins | Close wins | All wins |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| RNN | predicted | 89 | 79.64 | 99 | 86.9 | 86 | 86 | 86 |
| RNN | current | 92 | 67.95 | 137 | 48.9 | 64 | 64 | 65 |
| LSTM | predicted | 97 | 65.88 | 100 | 91.0 | 90 | 90 | 90 |
| LSTM | current | 97 | 63.2 | 145 | 46.2 | 65 | 65 | 65 |
| Transformer | predicted | 95 | 103.11 | 194 | 45.9 | 88 | 88 | 88 |
| Transformer | current | 95 | 100.48 | 293 | 17.1 | 43 | 43 | 47 |
| MLP | predicted | 96 | 76.84 | 138 | 68.1 | 94 | 94 | 94 |
| MLP | current | 94 | 74.94 | 184 | 41.8 | 73 | 73 | 75 |

See targeting.csv for the same comparison on hard maps. The training budget is shared between Battle and Survival. The paired.csv file reports differences in percentage points and 95% percentile intervals from 5,000 paired resamples of those fresh maps. These intervals measure variation across maps for one training seed only. They do not measure training variance or adjust for multiple comparisons.

## Dodging and firing

See combat_summary.csv for the 100 individually replayed standard Battles per final model on seeds 480000–480099. The moving opponent follows a seeded patrol while tracking its target. A dodge counts once per enemy shell if it passed through a position occupied by the player since launch, the player moved at least one radius from that position and survived that tick. The last_second_and_fired column restricts the counter to positions vacated in the previous 15 ticks. This describes behavior and cannot prove intent. Shots taken while moving are counted only if the shell actually launched and the tank changed position on the same tick.

## Does the eight-frame history help on hard maps?

The table gives successes per 100 hard rounds before and after replacing all eight observations with the latest one. MLP uses only the latest observation and serves as a consistency check.

| Policy | Survival | Repeated | Battle | Repeated |
|---|---:|---:|---:|---:|
| RNN | 0 | 0 | 63 | 47 |
| LSTM | 0 | 0 | 78 | 39 |
| Transformer | 2 | 2 | 74 | 63 |
| MLP | 0 | 0 | 52 | 52 |

## Duels

Each row covers 100 games on seeds 450000–450099. Outcomes are from the left side. Swap the models to check the effect of starting position.

| Left | Right | Won | Draw | Lost |
|---|---|---:|---:|---:|
| RNN | LSTM | 45 | 34 | 21 |
| RNN | Transformer | 73 | 15 | 12 |
| LSTM | RNN | 15 | 24 | 61 |
| LSTM | Transformer | 40 | 52 | 8 |
| Transformer | RNN | 22 | 16 | 62 |
| Transformer | LSTM | 7 | 48 | 45 |

The right player won 209 of 600 matches. Both tanks start with equal aiming error and their cannons ready. Use both starts together for comparisons.

| Model | Opponent | Won | Draw | Lost |
|---|---|---:|---:|---:|
| RNN | LSTM | 106 | 58 | 36 |
| RNN | Transformer | 135 | 31 | 34 |
| LSTM | Transformer | 85 | 100 | 15 |

## Training cost

These times come from each last training log entry, before the last checkpoint was written.

| Policy | Parameters | Seconds | Decisions/s |
|---|---:|---:|---:|
| RNN | 24160 | 97.45 | 41046 |
| LSTM | 21536 | 93.73 | 42677 |
| Transformer | 20096 | 130.36 | 30685 |
| MLP | 23888 | 76.4 | 52356 |

The CPU replay check regenerated all 24 featured recordings from the saved weights. All actions matched exactly. For each frame the check allows an absolute error of 0.000031 in floating-point values to account for CPU and GPU rounding. Discrete state must match exactly.
