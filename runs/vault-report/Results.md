# AGON · Sequence Vault results

Kaggle trained four policies on one Tesla T4 with training seed 475. Each received 3,000,000 pad decisions across 592,368 episodes. The 124 policy snapshots cover initialization through the final update. The training timers sum to about 127 seconds, excluding Kaggle startup, evaluation and export.

## How often did each model open the vault?

Each cell counts perfect codes out of 100 held-out seeds with two blank ticks and hidden cues. All checkpoints below are final.

| Symbols | RNN | LSTM | Transformer | MLP |
|---:|---:|---:|---:|---:|
| 3 | 100 | 100 | 100 | 0 |
| 5 | 100 | 100 | 100 | 0 |
| 8 | 68 | 99 | 100 | 0 |
| 12 | 1 | 44 | 60 | 0 |
| 16 | 0 | 3 | 3 | 0 |

At eight symbols the RNN pressed 95.75% of pads correctly, yet opened only 68 vaults. One wrong press is enough to lock a vault. On seed 480000 it missed the seventh symbol, then recovered on the eighth. The LSTM and Transformer got all eight right on that example.

At eight symbols, increasing the blank interval from 2 to 12 ticks reduced RNN completions from 68 to 36 and LSTM completions from 99 to 98. The Transformer opened all 100 at both delays. Attention retains direct access to all completed flash embeddings. The recurrent networks must preserve them through blank updates.

With memory cleared, no model opened an eight-symbol vault at the two-tick delay. Individual press accuracy ranged from 23.25% to 26.38%, near the 25% chance level. Showing the current cue raised all four completion rates to 100% in this condition.

These are paired results from one training seed. A one-code difference between LSTM and Transformer is too small to establish a general advantage. Model sizes and memory access differ. The 24,000 evaluation rows reuse the same 100 scenario seeds across conditions and models.

## Presentation material

- [Learning curve](../vault/learning.png), [length study](../vault/benchmark.png), [delay study](../vault/delay.png). Each figure also has a PDF version.
- [Comparison video](../vault-screens/Sequence-Vault.mp4), [action probabilities](../vault-screens/inspect.png), [research view](../vault-screens/research.png).
- [Raw test episodes](../vault/episodes.csv), [summary](../vault/summary.csv), [compute costs](../vault/compute.csv), [validation](../vault/validation.csv).
- Training logs, policy files and optimizer states are under each model in `runs/vault/`. The original Kaggle ZIP and console log are under `runs/vault-download/`. See [the methods](../../docs/VAULT.md) for the training protocol.
