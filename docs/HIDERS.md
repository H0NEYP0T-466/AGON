# Hide & Seek · AI hiders

Run `make start` and open [Hide & Seek](http://127.0.0.1:8126/#hide). Choose **Hider** beside the title. The orange agent now uses its own trained checkpoint. The blue seeker is the opponent. Choose **Seeker** to return to the original experiment.

For a quick demonstration, choose **Kaggle · 5M**, seed **466**, **Transformer · Final** in the seeker menu, **Long · 10 ticks** and **8-frame history**. The final RNN and Transformer hiders escape. The final LSTM is caught on tick 26. Switch to **Tracker** to see how the same three hiders handle a scripted pursuer.

## What to watch

- **Arena** compares RNN, LSTM and Transformer policies at initialization, a selectable intermediate checkpoint and the final checkpoint. Each panel has its own pursuit on the same starting layout. Click a panel to restart it, pause, step and inspect the policy’s next move and sighting history.
- **Spectator** shows both agents, their trails and their sight cones. Spotted means the blue seeker sees the orange hider. **Hider view** hides the seeker's trail and only draws the seeker when the hider can see it. A blue arc shows the direction of nearby footsteps even behind walls. It gives no distance.
- **Play** lets you control the orange hider against the selected seeker. Arrow keys move, Q and E turn and Space waits. Both actors choose moves from the same pre-turn state. The seeker resolves its action first and can tag before the hider moves. The simulator checks again after the hider moves. Sharing a tile or being one tile in front of a seeker with clear sight counts as a tag. Survive all 96 moves to escape.
- **Research** shows escapes, mean survival time, the proportion of played ticks spent outside the seeker's sight and mean return. Repeated frame replaces the hider's history with eight copies of the current observation. This changes the input distribution. The test measures sensitivity to history and cannot establish a precise memory duration.

## Which seeker is chasing?

| Selection | Information and movement |
|---|---|
| Seeded seeker | The map seed selects one of the three scripts below. |
| Scout | Gets a position update every ten ticks. |
| Tracker | Gets a position update every six ticks. |
| Hunter | Gets a position update every three ticks. |
| RNN, LSTM or Transformer · Final | A frozen 5M seeker from the original [seeker benchmark](HIDE.md). Each panel has its own eight-observation seeker history. No periodic position updates. |

The scripted pursuers start from the hider's opening position as their target. Direct sightings and periodic position updates refresh it. They follow a shortest path to that position and turn to search if they reach it. The closed shutter blocks movement. A more frequent update can produce a different chase, so the labels describe the sensor intervals and do not guarantee a difficulty ranking.

## Training and evaluation

The private [Kaggle notebook](https://www.kaggle.com/code/h0neyp0t/agon-hider) trains a separate policy for each architecture from scratch with PPO. Each receives 5M decisions on seed 473. The MLP sees only its current observation. The sequence models receive the latest eight, padded at reset with copies of the initial observation. The shared PPO settings, action mask and room geometry are described in [the seeker guide](HIDE.md).

Inputs have 21 components. The first 19 use the hider's own position, heading, motion, time, blocked flag, eight wall measurements and a sighting with relative seeker coordinates. The final two give the signs of the relative horizontal and vertical position when the seeker is within five grid steps in Manhattan distance. These two signs are zero outside hearing range. Direct visual coordinates are zero outside the 90° six-tile sight cone or behind cover.

Each decision earns 0.055, with penalties of 0.13 for exposure, 0.10 for proximity within three steps and 0.07 for walking into a wall. The reward adds 0.11 times the increase in Manhattan distance during the hider's move, capped at seven tiles before and after. Escape earns 7 and capture costs 6. The simulator can use hidden positions to score a move. The network receives only its observation window.

The first training run used the standard opening throughout. The second run also practices nearby encounters on about half of the training resets. It adds 0.065 per training decision, 0.085 for a new tile and a 0.12 penalty for immediate reversals, and starts with a higher entropy coefficient of 0.045. The evaluation rules and starting positions are unchanged. Several training settings changed together, so the comparison cannot isolate their individual effects.

- The primary benchmark uses 410000–410099 with the three scripted opponents. The follow-up evaluation compares both runs on 500000–500099 because the first benchmark informed training changes.
- The head-to-head experiment uses 490000–490099 at both shutter delays. Four hider architectures, two controls and three frozen seeker policies give 3,600 matches. The neural seekers were trained against scripted routes. They can miss unfamiliar targets, so compare with Random and Wait. This is a transfer test. The agents did not train together.
- All maps share one layout family. Trials use one training seed per role.

## Artifacts and reproduction

Use `make flee-demo` for the CPU pilot, `make flee-notebook` to regenerate the notebook, `make flee-kaggle` to submit, `make flee-fetch` to retrieve the output, and `make flee-import` to install into a fresh destination. `make flee-report` evaluates the installed seekers and hiders. Run `make test` for simulator and API checks. With the app running, `make flee-browser` tests the browser workflow and `make flee-record` records it. Set CHROME to a compatible Chromium executable if necessary.

The installed weights and logs are in `runs/flee/`. The private notebook output ZIP and console log are in `runs/flee-download/`. The first experiment is preserved under `runs/flee-v1/`. The comparison report, additional episode table and trained opponent results are in `runs/flee-report/`. Presentation files are in `runs/flee-screens/`.
