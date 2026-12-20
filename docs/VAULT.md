# Sequence Vault

Open [Sequence Vault](http://127.0.0.1:8126/#vault) after `make start`. Press Play replay. The center flashes one colored shape per tick, then goes dark. All nine agents watch the same flashes and share the same shuffled layout. Each white runner travels from the center to one of the four pads, activates it once and returns. Repeated symbols require separate presses. Select a tile during recall for the action distribution, value estimate and previous presses. Selecting a completed tile takes you back to its first recall decision.

Use **Play** to try a code with arrow keys, clickable pads or labeled buttons. **Research** compares all four final policies on paired seeds and shows per-position accuracy. The selected length, delay and recall mode filter the tables. The figures below the tables have their own fixed conditions in the titles.

## Rules and model inputs

- Four symbols map to four cardinal pads through a fresh permutation. A seeded NumPy generator spawns independent streams for the code and layout. The code is sampled with replacement. The layout stays fixed across length or delay changes for a given seed.
- A code has 3, 5, 8, 12 or 16 flashes. A blank interval of 0, 2, 6 or 12 ticks follows. There is no movement or action sampling in either phase. One display tick takes 0.85 seconds at normal speed.
- Each recall slot is one action. Travel and return are automatic, so the position at each decision is always the center. A shared output permutation maps learned symbol logits to pad directions. This removes pathfinding as a confound. The game tests ordered recall and does not measure learned locomotion.
- A correct press earns +1 and a miss earns −1. A perfect attempt earns +3 on the final press. A miss permanently locks the vault for that round. Remaining attempts still count toward slot accuracy. The fixed number of slots prevents repeated partial credit.
- The replay and human interfaces display feedback. Policies receive no correctness, reward, seed, future hints or previous actions as inputs. All recall decisions can therefore be computed in parallel. The game never supplies the answer as a training label.
- Each recurrent policy reads the flash embeddings modulated by learned position vectors followed by zero-input blank ticks. The final recurrent state is multiplied by a learned query for the current recall position. The Transformer uses four-head attention from each slot query to the completed presentation and blanks. There is no interaction across recall queries or across episodes. All presentation tokens precede every decision. Delay makes the recurrent state evolve, while attention retains access to every flash. This is a difference in memory design, not a uniform decay mechanism.
- The MLP sees the current slot and layout. All policies can also see the current symbol in **Cue visible** mode. During training 12% of codes on average have this hint. **From memory** gives zero hints. **Memory cleared** also zeros the presentation embeddings before encoding while retaining the slot and layout. The MLP has no flash history to erase.
- The networks share a two-layer tanh head with an actor and critic. Parameter counts differ and are shown in Research. The Transformer is a single attention readout over a completed presentation. This game uses the full presentation instead of the eight-observation window used elsewhere in AGON.

## Training and reproduction

Kaggle seed 475 uses three million pad decisions per model, including the MLP. The initial, halfway and final checkpoints correspond to 0, 1.5M and 3M decisions. Every 100k checkpoint is selectable. Full episodes have approximately 2,500 decisions per update across a batch. The curriculum adds lengths 5, 8, 12 and 16 at 200k, 500k, 1.05M and 1.9M. A few short batches of lengths 3 or 5 align each checkpoint to an exact multiple of 100k. Training samples blank delays 0, 2 and 6 with probabilities 45%, 35% and 20%. The 12-tick test measures extrapolation.

Clipped PPO uses Adam at 0.002, four full-batch epochs, discount 0.99, GAE factor 0.95, clip 0.2, squared value loss weight 0.15, entropy bonus 0.02 and gradient norm limit 0.5. Every update starts with fresh, complete episodes. The numeric training data are generated online. Validation uses seeds 470000–470049. Final greedy evaluation uses 480000–480099 across five lengths, four delays and three recall modes. Short codes can recur between splits by chance. Each reported condition has 100 paired codes. The same codes recur across conditions.

- `make vault-local` generates a separate 200k CPU demonstration with seed 476. It mainly trains short codes. The run can resume from the last saved checkpoint.
- `make vault-notebook` regenerates the private [Kaggle notebook](https://www.kaggle.com/code/h0neyp0t/agon-sequence-vault). `make vault-kaggle` submits a new version. The first code cell supports restoring an extracted run via `resume_from`.
- `make vault-fetch` downloads the output archive and console log. `make vault-import` verifies the archive and reproduces the benchmark before activation. It preserves any installed run by refusing to overwrite its directory.
- `make vault-browser` tests the local app and `make vault-record` records the comparison for slides with Playwright and FFmpeg. The tests expect both the full and local runs.
- The [results](../runs/vault-report/Results.md), `runs/vault/` data and `runs/vault-screens/` are included in the complete handoff ZIP. Rebuild the frontend with `make build` after a fresh install.
