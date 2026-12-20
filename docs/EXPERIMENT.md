# Velocity experiment

## Data and task

This is on-policy reinforcement learning. The training data comes from interacting with a deterministic simulator. A transition records chronological observations, the sampled action, reward, termination and truncation flags, previous log probability and value estimate. After several optimizer passes the algorithm discards the rollout and collects new experience.

The circuit is a positive radial function sampled at 512 angles, horizontally stretched by 1.5. The seed controls four sinusoidal phases. Width and harmonic amplitudes change on hard tracks. The car starts at angle zero facing the forward tangent. A single decision is one discrete physics update. The car is a point for boundary checks. The sprite is illustrative. The game models steering inertia, drag and acceleration and uses normalized simulation units.

- Seven actions in order are throttle, left with throttle, right with throttle, coast, left, right and brake. Steering relaxes toward the action and speed is clamped to 0–5.
- Each observation contains 14 values. The first seven are normalized speed, steering, signed radial lane offset, sine and cosine of heading error and two bend measurements 12 and 30 angular samples ahead. The remaining seven are first-hit ray distances sampled from −1.5 to +1.5 radians at 12 discrete ranges and scaled by 72. There are no raw pixels or seed IDs in the inputs.
- A lap requires crossing twelve ordered angular sectors. Progress is signed angular travel divided by 2π. Reversing costs progress. Recrossing a gate cannot earn it twice. A boundary crossing is a crash. Completion or crash terminates the episode. An unfinished run truncates at 320 actions.
- The reward per step is `8 Δθ + 0.4 gate + 6 finish − 4 crash − 0.018 − 0.13 offset² − 0.08 (1 − cos(heading_error))`. Δθ is the wrapped signed change in radians. Offset is in half-widths. Event terms are binary. The crash check takes precedence over a last-gate award.

## Architecture comparison

All policies use a 32-feature tanh embedding, a backbone, a 48-unit tanh layer and separate action and value heads. The shared training method is clipped PPO. The actor outputs logits over seven actions. The critic estimates discounted return.

| Model | Backbone | Trainable parameters |
|---|---|---:|
| Vanilla RNN | 112 tanh units | 22,648 |
| LSTM | 48 gated units | 18,968 |
| Transformer | Width 40, four heads, positional embeddings, residual attention and feed-forward block | 17,640 |
| MLP | 96 then 128 units on current features | 22,648 |

For reproducible histories, all sequential models recompute the last eight observations at each decision. On reset the first observation fills missing history. A complete eight-frame prefix travels with each shuffled decision during PPO updates. The RNN and LSTM are unrolled within this window. The Transformer uses the latest observation as its sole query over past and current keys. This single-block causal readout has no future frames to mask. The MLP discards the first seven entries. This task compares short-history policies and does not establish long-context superiority. Parameter counts vary slightly.

Each update collects 50 decisions across 200 headless circuits. Rewards from true terminal states end the return. At the time limit, bootstrap once with the final state's critic before resetting. Compute GAE with discount 0.99 and lambda 0.95, normalize advantages, then run four shuffled passes of 1,000-window minibatches. PPO ratio clipping is 0.2, gradient norm cap 0.5, Adam initial learning rate 0.00065. The schedule decays learning rate and entropy weight. See agon/train.py for the exact loss.

## Evaluation protocol

| Use | Seeds | Notes |
|---|---|---|
| Training | 1000–349999 | Sampled with replacement on reset |
| Validation | 360000–360031 | Fixed greedy comparisons at saved steps |
| Test | 410000–410099 | 100 standard and 100 hard circuits, matched seeds |
| Local history sensitivity | 470000–470099 | 100 new hard circuits |
| Web demo | 466 | Reserved track, independent of the optimizer seed |

The full experiment trains four models for two million transitions each. Initial, one million and two million weights produce the 3 × 3 display and the MLP comparison. Validation also records every 100,000 steps. best.pt tracks validation return independently. Training uses stochastic sampling. Replay and official evaluation take the largest action logit. An untrained greedy policy can keep braking until timeout. A blank per-update return means no episode ended during that update.

The app and evaluation use the same physics. The original saved demo replay comes from the training archive. New seeds run local CPU inference. Small floating-point differences can change decisions in near-ties. The 100-track test shares a generator with training. Hard tracks change width and bends together, so their separate causal effects are unresolved. Use success, crash and timeout rates together, and interpret speed only among cars that actually complete laps. A strong MLP result is plausible given the visible heading, curvature and sensor features.

## Report and presentation

1. Show the grid at seed 466 and play it once. Expand one policy to inspect action probabilities beside sensor rays. Change track and difficulty.
2. In Research compare the validation curve and the test table. Use the intermediate checkpoints to show when the agent first succeeds. Explain why testing a different track matters.
3. Use the CSVs for precise numbers. Each archive has 2,400 official episode rows at full budget. Six figures are provided as PNG and PDF. The local Results.md and history figure add a matched sensitivity experiment. A policy that reacts to repeated frames may be sensitive to input distribution as well as memory.
4. Explain that game experience replaces action labels, PPO is shared, and the backbone varies. Each archive is one training seed. Hardware and parallelism differ across GPU and CPU notebooks. Timing differences across those jobs do not isolate an architectural effect.
