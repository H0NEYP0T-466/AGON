# Hide & Seek · AI seekers

This page covers the **Seeker** role. Choose **Hider** to train or play the other side. See the [AI hider guide](HIDERS.md).

Open [the local game](http://127.0.0.1:8126/#hide) after running `make start`. Select **Kaggle · 5M**. The blue seeker is controlled by the selected checkpoint. The orange hider follows one of three reactive scripts. Its orange trail and alert ring appear only in Spectator view. Switching to **Seeker view** hides the opponent outside the seeker's line of sight. The darkened layout and trail help the viewer follow the scene. The network receives numbers, never the rendered map.

## What changed in version 2

The map grew from 19 × 13 to 29 × 19 tiles. The seeker's vision narrowed from 120° to 90° and its range dropped from eleven tiles to six. Both model inference and manual play use the new rules. A tick gives the seeker one decision. The 96-tick limit allows up to 16 seconds of pursuit at normal speed.

The seed controls the layout and starting direction. **Seeded hider** also uses it to choose one of these plans.

| Plan | While undisturbed | After a close encounter |
|---|---|---|
| Hold | Wait in the first hiding spot | Move every other tick until safe, then hide again |
| Relocate | Move once to the far corner | Flee on two out of three ticks, then hide again |
| Double back | Loop around the outside of the crates | Flee on two out of three ticks and keep moving after losing the seeker |

The hider reacts when the seeker comes within five horizontal and vertical steps combined after reaching the inner doorway. At two steps or less it reacts even on the entry route. Proximity is a scripted hearing rule that works through walls. During a retreat, the hider only takes steps that increase this distance. It prefers cover, paths with several exits and continuing in the same direction. If boxed in, it waits. Even outside a retreat it cannot walk onto the seeker or into an adjacent tile. The seeker acts first and can still catch it before it reacts.

In **Play**, try seed 466 with the short shutter. Move east six times, south four times and east five more times. The hider reacts to your approach near the lower door. Restart and wait 15 times to see the undisturbed route.

For a side-by-side comparison choose **Kaggle · 5M**, seed **410005**, **Double back**, **Long · 10 ticks** and **8-frame history**. On this map the final RNN timed out, the LSTM caught the hider on tick 55 and the Transformer caught it on tick 40.

## Demonstrating memory

1. Start with seed 466. Choose **Double back**, **Long · 10 ticks** and a **1M** middle checkpoint. Slow the replay to 0.5× to see the hider turn and the shutter close.
2. Select a final seeker. The replay restarts. Pause, step through the shutter and inspect the eight sighting indicators. The initial observation fills the window until enough real history accumulates. The bars show probabilities from the policy. The replay executes the highest probability.
3. Switch to **Repeat current frame** on the same layout to replace the whole input window with eight copies of the current observation at every tick. The view switch and cone overlay affect only the drawing. The history switch changes inference and starts a new simulation.
4. In **Play**, use the arrow keys to move and face a direction. Q and E rotate a quarter turn. Space waits. Each command advances the simulation one tick. The hider's head start is already complete. A tag requires sharing a tile or facing the hider on an adjacent tile with clear sight. Move onto the same square or face the hider before it takes its next step.
5. In **Research**, compare the two shutter timings, the MLP and the history control. Download the training archive, primary results, individual episodes and plots. The separate opening-cue experiment removes just the first glimpse and preserves all later inputs. The Arena download icon exports a recorded scenario, including spectator state, decisions, checkpoint identity and settings.

## Environment and training

Partitions, crates and open doorways create connected rooms. The seed sets doorway positions, obstacles, the hider's branch and its behavior. The hider moves for three preparation steps before the first decision. The shutter then blocks the entry for either two or ten observations. Layout and hider are held fixed when the delay changes.

A 90-degree field of view extends six tiles. The line traversal checks both touching cells on a corner crossing. The seeker receives 19 normalized features. These are x and y position, two heading components, displacement on each axis, remaining time, blocked movement, eight radial clearance readings up to six tiles, a visibility bit and two relative hider coordinates. The coordinate differences are divided by six along each axis, then clipped to the range from −1 to 1. Both are zero while hidden. The policy and critic receive no seed, hider script, hidden location or saved last sighting. A legal movement mask uses the four cardinal clearance readings. Turning and waiting remain legal.

The seeker has 96 decisions at six per simulated second. A tag ends the game with +9. Timeout ends it with −3. Each step costs 0.035. The first completed reacquisition earns 0.85 and a first visit to a tile earns 0.045. A blocked move costs 0.09. A training-only shaping term adds 0.19 times the decrease in shortest static floor distance to the hider during the seeker's move. The calculation holds the target fixed and treats the shutter as open. This term uses privileged simulator state to compute reward. Neither reward nor distance is passed to the networks. Only the first reacquisition pays a sighting bonus.

Each architecture starts from random weights. The recurrent models and the four-head attention model recompute the same eight-frame history. The latest Transformer query attends only to present and past observations. The MLP receives the latest frame. PPO collects 20 steps from 500 arenas, then performs four epochs with minibatches of 2,500 windows. Clipping is 0.2, discount 0.99 and GAE lambda 0.95. Adam starts at 0.00065. The terminal horizon has zero bootstrap. The resume file saves environment state, histories, optimizer and random streams. Use the same device and native layout when continuing.

## Reading the evidence

The primary evaluation uses 100 paired seeds from 410000 through 410099. Training uses 1000–349999 and validation uses 360000–360063. The local check uses 480000–480099. Map seeds differ across sets, but geography follows the same room template. Both delays start with the same hider strategy and layout. The seeker’s decisions can change the escape route. Mean capture time excludes escapes. Time to reacquire averages completed gaps only. The local report includes escapes in mean episode length and bootstraps paired differences across maps.

See the measured capture rates in `runs/hide/summary.csv`. The version 1 archive under `runs/hide-v1/` uses the previous arena and incompatible weights. A model may move toward a room immediately after a sighting and preserve the information in its own location. The ten-tick delay exceeds the eight-frame window. Success alone therefore cannot establish ten-tick recall. The repeat test also changes the input distribution. These data describe one training seed and scripted opponents.

## Reproduction and artifacts

- `make hide-demo` trains a local 100k pilot per architecture with 20 evaluation maps. The pilot uses seed 472. The full run uses 471.
- `make hide-notebook` rebuilds the self-contained [private notebook](https://www.kaggle.com/code/h0neyp0t/agon-hide-and-seek). `make hide-kaggle` submits it. Use your own notebook ID for another account.
- After training, `make hide-fetch` downloads the archive. `make hide-import` validates and installs it in a fresh destination. `make hide-report` runs the fresh-map study. The report is in `runs/hide-report/Results.md`. The separate `chases.csv` audit checks 600 single-game replays for moves into tag range or retreats that fail to widen the gap. It compares the hider's old and new positions to the seeker's position after its move.
- `make test` runs the regression suite. With the local server running, use `make hide-browser` or `make hide-record` for browser checks and the presentation clip. Set CHROME to the Chromium executable if needed. FFmpeg supplies the H.264 encoder.
- `runs/hide/` contains the manifest, model folders, training and validation logs, raw matches, summary tables and PNG/PDF curves. `runs/hide-download/` preserves the original Kaggle ZIP and console log. `runs/hide-screens/` contains screenshots and the MP4. Run `.venv/bin/python -m scripts.bundle` to rebuild the full three-game archive.
