# Hide & Seek results

Seed 471 · Tesla T4 · 5,000,000 decisions per model. Four training loops including validation took 395.61 seconds. The training archive includes the primary benchmark on seeds 410000–410099. The following check uses 480000–480099. Each row covers 100 matched maps. Both delays use the same starting layout and hider strategy. Escape paths react to the seeker.

## How much did the first glimpse help?

Mean times include the chase and the shutter, with timeouts counted as 96 moves. The masked trial removes the target position and visibility at the opening only. Repeat replaces all eight observations at each decision with copies of the current frame. The last two columns give the change in mean round length when the opening glimpse is removed, with a 95% paired bootstrap interval across maps.

| Seeker | Delay | Tagged | Mean ticks | Masked tags | Repeat tags | Extra ticks | Interval |
|---|---:|---:|---:|---:|---:|---:|---:|
| RNN | 2 | 98 | 29.33 | 52 | 12 | 34.69 | 27.76 to 41.79 |
| RNN | 10 | 85 | 58.65 | 59 | 3 | 12.48 | 7.45 to 17.71 |
| LSTM | 2 | 100 | 23.31 | 79 | 9 | 30.91 | 25.31 to 36.55 |
| LSTM | 10 | 97 | 50.97 | 92 | 11 | 4.21 | 1.59 to 7.29 |
| Transformer | 2 | 100 | 26.37 | 47 | 25 | 37.37 | 29.94 to 44.67 |
| Transformer | 10 | 100 | 39.26 | 47 | 8 | 30.11 | 24.5 to 35.7 |
| MLP | 2 | 88 | 48.29 | 88 | 88 | 0.0 | 0.0 to 0.0 |
| MLP | 10 | 80 | 63.11 | 80 | 80 | 0.0 | 0.0 to 0.0 |

## Training and local playback

Inference times include the simulator and overhead of running one game on CPU. The target is the first measured long-delay validation checkpoint at or above 80% capture.

| Seeker | Parameters | Training s | Episodes | CPU ms/decision | First ≥80% |
|---|---:|---:|---:|---:|---:|
| RNN | 22808 | 92.75 | 77794 | 0.496 | 4000000 |
| LSTM | 19128 | 90.69 | 86742 | 0.551 | 4000000 |
| Transformer | 17800 | 128.41 | 108261 | 0.662 | 2500000 |
| MLP | 22808 | 75.93 | 65022 | 0.312 | 4000000 |

An observed timeout occurred with RNN on seed 480012 at delay 2 against Hold.

The MLP receives the latest frame only. Even a memoryless policy can store information through position or facing direction and can search both rooms. A ten-tick shutter exceeds the eight-observation input window. The results measure one training seed, one layout family and scripted opponents. Replacing history changes the input distribution, so a drop does not by itself demonstrate recall of the initial cue.
