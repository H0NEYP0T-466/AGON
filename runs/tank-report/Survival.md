# Survival specialists

Final models on 100 fresh moving-opponent maps (480000–480099). The original PPO results use the same maps. Survival requires all 180 ticks without a hit. The controller and shell predictor are evaluated together. Training used one random seed.

| Model | Difficulty | Original PPO | Shell predictor | Mean seconds |
|---|---|---:|---:|---:|
| RNN | Standard | 0 | 100 | 12.00 |
| RNN | Hard | 0 | 97 | 11.93 |
| LSTM | Standard | 6 | 100 | 12.00 |
| LSTM | Hard | 0 | 92 | 11.79 |
| Transformer | Standard | 4 | 100 | 12.00 |
| Transformer | Hard | 3 | 95 | 11.89 |
| MLP | Standard | 4 | 41 | 9.11 |
| MLP | Hard | 0 | 19 | 7.50 |
