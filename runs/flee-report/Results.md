# Hide & Seek · Hiders

Seed 473 · Tesla T4 · 5,000,000 decisions each · 350.08 seconds for training and validation.

## Scripted pursuit

Each row covers the same 100 seeded layouts (410000–410099). The seeker updates its target from direct sightings and periodic beacons. Escape requires lasting all 96 moves. Hidden time is the percentage of played ticks ending outside the seeker's sight. The repeated-frame trial replaces only the hider's history.

| Hider | Delay | Escapes | Mean ticks alive | Hidden time | Repeated frame escapes |
|---|---:|---:|---:|---:|---:|
| RNN | 2 | 84 | 90.82 | 69.874% | 32 |
| RNN | 10 | 86 | 92.33 | 76.27% | 41 |
| LSTM | 2 | 0 | 67.56 | 69.39% | 0 |
| LSTM | 10 | 0 | 70.26 | 74.21% | 0 |
| Transformer | 2 | 89 | 95.03 | 70.736% | 42 |
| Transformer | 10 | 84 | 90.93 | 76.872% | 67 |
| MLP | 2 | 22 | 85.73 | 60.446% | 22 |
| MLP | 10 | 46 | 92.47 | 66.973% | 46 |

## Additional layouts

These 100 maps (500000–500099) were reserved for a follow-up check after changing the training starts. All runs use the same standard launch, pursuit and evaluation rewards. These are new map seeds from the same layout family.

| Training | Hider | Delay | Escapes | Mean ticks alive | Hidden time |
|---|---|---:|---:|---:|---:|
| Original | RNN | 2 | 0 | 42.76 | 65.926% |
| Original | RNN | 10 | 0 | 47.92 | 74.666% |
| Original | LSTM | 2 | 0 | 40.3 | 62.159% |
| Original | LSTM | 10 | 0 | 47.3 | 80.085% |
| Original | Transformer | 2 | 38 | 80.46 | 60.751% |
| Original | Transformer | 10 | 61 | 90.79 | 70.206% |
| Original | MLP | 2 | 0 | 46.07 | 64.684% |
| Original | MLP | 10 | 0 | 50.96 | 72.606% |
| Practice | RNN | 2 | 88 | 91.56 | 66.175% |
| Practice | RNN | 10 | 81 | 91.64 | 75.055% |
| Practice | LSTM | 2 | 0 | 64.89 | 67.391% |
| Practice | LSTM | 10 | 0 | 69.2 | 73.194% |
| Practice | Transformer | 2 | 85 | 94.2 | 66.975% |
| Practice | Transformer | 10 | 86 | 91.53 | 74.631% |
| Practice | MLP | 2 | 12 | 82.76 | 58.446% |
| Practice | MLP | 10 | 49 | 92.04 | 65.96% |

## Transfer to trained seekers

Each pairing uses 100 fresh map seeds (490000–490099) at each delay. The seeker receives its standard limited observations without a beacon. Both sides choose greedily from their frozen checkpoints. Random and Wait are untrained hider controls. The seeker policies were trained against scripted routes, so an escape can also reflect an unfamiliar route or failed search. These trials use a single training seed per role.

| Hider | Seeker | Delay | Escapes | Mean ticks alive | Hidden time |
|---|---|---:|---:|---:|---:|
| RNN | RNN | 2 | 37 | 59.45 | 69.941% |
| RNN | RNN | 10 | 42 | 72.55 | 79.008% |
| LSTM | RNN | 2 | 5 | 54.89 | 82.11% |
| LSTM | RNN | 10 | 16 | 72.35 | 86.883% |
| Transformer | RNN | 2 | 50 | 60.61 | 91.767% |
| Transformer | RNN | 10 | 76 | 86.32 | 93.061% |
| MLP | RNN | 2 | 41 | 53.62 | 85.752% |
| MLP | RNN | 10 | 76 | 90.84 | 92.217% |
| Random | RNN | 2 | 32 | 38.23 | 94.115% |
| Random | RNN | 10 | 63 | 67.66 | 96.172% |
| Wait | RNN | 2 | 0 | 5.0 | 60.0% |
| Wait | RNN | 10 | 56 | 59.48 | 97.36% |
| RNN | LSTM | 2 | 33 | 52.9 | 76.125% |
| RNN | LSTM | 10 | 74 | 85.26 | 86.312% |
| LSTM | LSTM | 2 | 26 | 64.69 | 87.571% |
| LSTM | LSTM | 10 | 67 | 74.11 | 96.141% |
| Transformer | LSTM | 2 | 27 | 43.44 | 85.52% |
| Transformer | LSTM | 10 | 48 | 59.72 | 88.848% |
| MLP | LSTM | 2 | 73 | 83.67 | 90.343% |
| MLP | LSTM | 10 | 33 | 65.2 | 83.788% |
| Random | LSTM | 2 | 34 | 39.51 | 94.406% |
| Random | LSTM | 10 | 70 | 72.51 | 96.745% |
| Wait | LSTM | 2 | 0 | 5.0 | 60.0% |
| Wait | LSTM | 10 | 44 | 49.52 | 96.85% |
| RNN | Transformer | 2 | 27 | 52.84 | 79.788% |
| RNN | Transformer | 10 | 43 | 80.08 | 87.063% |
| LSTM | Transformer | 2 | 10 | 34.47 | 78.503% |
| LSTM | Transformer | 10 | 44 | 58.76 | 96.937% |
| Transformer | Transformer | 2 | 50 | 76.12 | 80.032% |
| Transformer | Transformer | 10 | 53 | 85.37 | 90.629% |
| MLP | Transformer | 2 | 24 | 70.28 | 61.483% |
| MLP | Transformer | 10 | 52 | 82.7 | 78.077% |
| Random | Transformer | 2 | 9 | 15.26 | 81.127% |
| Random | Transformer | 10 | 3 | 20.38 | 83.808% |
| Wait | Transformer | 2 | 0 | 5.0 | 51.2% |
| Wait | Transformer | 10 | 0 | 13.0 | 84.615% |
