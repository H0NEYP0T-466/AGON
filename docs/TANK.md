# Tank Arena

Choose Tank Arena beside the AGON logo or open http://127.0.0.1:8126/#tank. Run `make start` from the project root. The app uses local CPU inference. The menu selects saved weights. On this workstation the Kaggle run has 4M decisions per architecture and the local pilot has 100k. A fresh install needs g++ with C++17 in addition to the dependencies in the README.

## Live demo

The default map (seed 466) is an illustrative example from outside the evaluation sets. All three final policies dodge two shells and win with a direct hit while moving. The winning shots launch at 149.5, 124.9 and 113.4 units for RNN, LSTM and Transformer respectively. Try **LSTM · Final** at half speed to show a single accurate shot, or **Transformer · Final** to show a second shot while the first is still in flight. Change the seed to test other layouts. Use the 100-map results in Research to describe typical performance.

1. In **Arena** start with Battle and Moving tank on Standard. Use the final-model buttons to follow one tank. Switch between Predict movement and Aim at current position on the same map. The green crosshair marks the desired target. The dashed line follows the actual barrel and can lag when it rotates. The range readout uses map units. The tanks initially start at least 280 units apart. The red tank patrols and fires orange shells. The policy starts on the left and fires blue shells. Watch shots and dodges on the final row. A dodge counts when a shell crosses a position the player vacated since launch. Columns share the same map and patrol settings. Each panel runs independently. Change the middle checkpoint from 2M to 10k to inspect early learning. The final checkpoint is the actual last update. The other available steps run in 10k intervals through 100k and 100k intervals thereafter.
2. Click a tank panel. Pause just after the enemy fires, show previous shell positions, then advance one frame. The pale dots reconstruct the past positions the model could see. The rays show how far it can move in each direction. The probability bars show the policy's distribution over the next command. The agent executes the largest probability in replays. The value head estimates discounted return. A high estimate means a high expected return under the training reward.
3. A win in Battle requires hitting the opponent. A timeout counts as a draw. Choose Stationary tank to try the same map with a fixed shooter. In Survival the player's weapon is disabled. In **Duels** choose two final networks and swap sides. The head-to-head table counts wins, draws and losses from the row model’s perspective. Choose Both sides to combine outcomes for each pair. Left start isolates each direction.
4. In **Play**, press Start, then steer with arrow keys or the touch buttons. Use the pointer to aim the turret independently of the hull. Without a pointer command the gun follows the hull. Press A or D to strafe and hold Space to fire while moving forward or sideways. Select a patrolling tank, a stationary tank or a trained opponent. The player starts on the left.
5. In **Research** compare Standard with Hard, then compare the final model with the repeated-frame control. Show the full table including the memoryless MLP, idle and random agents. Click Training ZIP for the underlying weights, logs, plots and raw matches. The download icon beside the replay speed saves the current simulation as JSON.

The seed field controls gameplay. The training seed identifies how a policy was initialized and how its training maps were drawn. The timer displays simulation time at 15 decisions per second. A default match lasts 180 decisions or 12 simulated seconds, independent of playback speed. The live game waits for the server after each command.

## Survival

In **Arena** or **Play**, choose **Survival** to configure **Round time** and **Enemy fire**. Round time runs from 12 to 60 simulated seconds in 12-second increments. Default fire preserves the original cadence for the chosen seed and difficulty. A custom rate schedules 14 to 30 shots per 12 seconds in increments of two. For example, 36 seconds at 20 shots per 12 seconds schedules 60 enemy shots. The first shot is on tick four. An early hit ends the round before the remaining shots are fired. The maximum setting allows up to 15 active shells, while each policy still observes only the nearest six.

Set both values, then press **Run** to start the new simulation. The exported replay includes the duration in seconds and the shots per 12 seconds, with zero indicating the default rate. The Research results, training, Battle and Duels retain their original 12-second rules. Custom settings let you test generalization beyond the measured benchmark.

Choose **Kaggle · 4M → Survival → Shell predictor** in Arena. Each model button starts its replay from zero, even after the previous tank finishes. Select **Original PPO** for the original mixed-mode policy on the same seed. Local pilot weights cover the mixed policy only. Both options keep the same physics, enemy, time limit and disabled cannon. In Research, switch the policy and difficulty to see the corresponding scores and training download. Try 10k as the middle checkpoint to see early learning. By 2M examples most Standard layouts are solved.

Each Survival specialist learns both components of projectile velocity by supervised regression on four million generated tracks. RNN, LSTM and Transformer see eight positions. MLP sees the current position. All four use the same deterministic movement controller. Data generation samples directions, speed magnitudes from six to nine units per tick, ranges and offsets. Some training windows include truncated motion or reversals. Training uses mean squared error with Adam on batches of 1,000 and a decaying learning rate starting at 0.0015. A checkpoint step counts one training example here. A PPO step counts one game decision. Comparing training efficiency across the two methods would require accounting for that difference.

At runtime the controller associates sightings of nearby shells by nearest position after compensating for tank movement. The model estimates motion in the tank's coordinate frame. For each candidate action the controller projects the closest encounter over ten ticks and sums risk across shells. It also considers available clearance and favors the open region near (156, 120) to leave room for dodging. It can wait, drive forward, reverse or strafe either way. The movement bars show normalized relative scores. The risk of waiting is a sum that can exceed one. The controller can miss a future bounce or swap tracks when shells cross. It has no access to true velocity or future positions.

See `runs/tank-report/Survival.md` for the separate CPU evaluation. The original mixed PPO Survival scores remain in `Results.md`. On Kaggle's Hard maps 410000–410099, the final sequence models survived 95, 97 and 95 rounds for RNN, LSTM and Transformer. All three fell to zero when the latest frame was repeated eight times. MLP remained at 21. This comparison shows dependence on history for this predictor and controller. It uses a single training seed.

The separate private [Survival notebook](https://www.kaggle.com/code/h0neyp0t/agon-tank-survival) is in `notebooks-survival/`. The ZIP and log are in `runs/survival-download/`, the extracted run in `runs/survival/` and the presentation clip in `runs/tank-screens/Survival.mp4`. For a fresh run use `make survival-kaggle` then `make survival-fetch` after the notebook finishes. Use `make survival-import` to install a trusted download in an empty destination. Run `make survival-report` after `make tank-report`. The server detects the specialist weights alongside the full mixed run. Run `make survival-record` with the server running to capture the LSTM replay.

## What the original PPO models learn

The environment supplies the training examples online. Each agent learns a policy and a value function with clipped PPO. During training it samples actions, collects transitions in 500 independent arenas for 20 decisions, computes generalized advantage estimates, then optimizes for four epochs in minibatches of 2,500. Adam starts at 0.00065, discount is 0.99, GAE lambda is 0.95 and the clipping threshold is 0.2. The learning rate and entropy bonus decay over the budget. See `tank/learn.py`, `agon/policy.py` and `agon/train.py`.

The observation has 40 numbers. Six encode normalized tank position, heading, cooldown and mode. Three give relative opponent bearing and range. Eight measure local clearance. Another 18 encode the relative positions and presence of the six closest shells. They omit the velocity vector, age, owner and stable identity of each projectile. The final five inputs give the observed opponent position, scalar shell speed and relative turret angle as a cosine and sine. A short history makes it possible to estimate motion, although nearby shells can change order. The tank can see shell positions through cover. The policy has no pixel input.

- **RNN** compresses the last eight observations using a tanh recurrence.
- **LSTM** uses input, forget and output gates over the same window.
- **Transformer** uses learned positions and four attention heads. The latest observation queries only the current and earlier observations.
- **MLP** receives the latest observation only. It measures what can be learned from one frame.

At reset the initial observation fills the entire history. During training each rollout cut retains the previous observations. Completed arenas reset separately. Every policy starts from random weights. Training seeds for layouts range from 1000 to 349999. The validation maps are 360000–360031. Each layout seed also selects the training mode and difficulty, with approximately three quarters Battle and one quarter Hard.

## How targeting works

A second, smaller network of the same architecture learns to predict the opponent's displacement over the next eight ticks. It uses eight target positions relative to the latest one plus the observed positions. The MLP sees only the latest position. The 16-wide predictor is trained on real rollout windows using a squared error loss. Windows crossing a reset are excluded. There are no future positions in the input. The tracking loss is recorded as `tracking_mse` in each training log.

At each decision the learned output estimates average target velocity. A deterministic controller projects that velocity over the estimated shell flight time, capped at 18 ticks, and turns the barrel toward the resulting point at up to 0.19 radians per tick. The target estimate uses the pre-move positions. The shell leaves after movement, then travels independently and can bounce. This is a hybrid system. The predictor learns target motion, the controller rotates the barrel and the PPO policy decides how to drive and when to fire. The zero-step model also has the mechanical controller. In the current-position control the controller still works and the displacement estimate is set to zero. In Duels this switch affects the left policy only.

Direct hits require an individual shell to reach the rival without a bounce. A close direct win also requires range at launch of at most 165 units. This distinguishes a successful bank shot from a direct shot and prevents moving closer after firing from inflating the close-win count. Neither the rendering nor the model gets future collision information.

## Rules and rewards

The same C++17 stepping code powers training, replays and live play through a Python wrapper. Seeded cover leaves a central route open. The scripted tank moves between seeded firing positions on the right side of the map. Its two-axis patrol changes direction as it tracks the player with seeded aim error. The policy receives no patrol coordinates beyond the observations of its opponent. It starts firing at tick 4 and shoots every 22–27 ticks on Standard or 14–19 on Hard. Shells travel 6–7 or 8–9 units per tick respectively. Each step has five collision substeps. Walls reflect the appropriate velocity components, including both at a corner. Shells expire after 90 ticks. Player cannons cool for 15 ticks. A player can be hit by a ricochet after five ticks of grace. The scripted tank cannot hit itself. Simultaneous hits draw. In a duel the right policy sees coordinates rotated 180 degrees so both agents see their own spawn on the left. Both duelists start with a ready cannon and equal absolute aiming error. Each pairing plays both sides to control for map asymmetry and movement order.

The thirteen commands are wait, forward, reverse, turn left, turn right, fire, forward left, forward right, strafe left, strafe right, both strafes with fire and forward with fire. In Survival the fire component has no effect. A loss costs 6. A successful Survival round earns 5. Battle pays 9 for a close direct win, 2 for a longer direct win and 0.75 for a ricochet win. Range shaping favors approaching the 60–108 unit band and penalizes backing out. Shots taken beyond 165 units cost 0.85. Survival rewards staying alive and lateral movement. Battle adds aiming and legal-shot rewards plus a cost for leaving a ready cannon idle. Both modes reward improving projected clearance from an approaching enemy shell within the next 18 ticks. This shaping term uses velocity only in computing the reward. The actor still receives positions alone. Both modes penalize blocked movement and invalid fire. See `tank/arena.cpp` for exact coefficients. The horizon is a terminal game rule. Neither timeout nor elimination carries value into the next episode.

The first full experiment (`tank-2`) learned to dodge but the final policies never fired during greedy evaluation. All 600 duels were draws. Its original notebook and ZIP remain under `runs/tank-v2/`. The second experiment (`tank-3`) changes Battle incentives, increases the invalid-fire penalty, and rotates the right player's view in duels. The previous training download and notebook are under `runs/tank-v3/`. The third experiment (`tank-4`) adds the moving opponent, strafe-and-fire commands, an evasion reward, equal duel starts and more Battle training. Its checkpoints have twelve outputs. Its archive remains in `runs/tank-v4/`. The current experiment (`tank-5`) introduces the independent turret, motion predictor, forward firing, shorter cover, smaller initial heading variation and range and direct-hit rewards. Results across these environments should be reported separately.

## Evidence and limits

Use `runs/tank-report/Results.md` for the measured tables. The main Kaggle evaluation uses 100 matched maps at 410000–410099. The six ordered pairs use 450000–450099. The separate CPU check uses 480000–480099. See `targeting.csv` and the PNG and PDF chart for the comparison with prediction disabled, plus `current_target_matches.csv` for the corresponding raw matches. See `combat_summary.csv` for the number of rounds in which each final policy both dodged and fired, plus the number in which it fired while moving. This metric requires a shell to cross a prior position occupied after launch. The last_second_and_fired column also counts the stricter case of leaving that position within the last 15 ticks. Neither measure can identify intent. In the hard-map history test we replace the window with eight copies of the latest observation at inference. A score drop can signal use of temporal context. This is an input perturbation, so it cannot identify the learned strategy. A single training seed cannot establish a general architecture ranking. The benchmark opponent follows a seeded patrol. Tournament opponents make decisions using their own networks, so the scores measure transfer to different opposition.

- `runs/tank/` contains summary, episodes, games and duels CSVs. Each model directory contains the PPO training log, validation, configuration, numbered weights, best validation checkpoint, resume checkpoint and recorded matches. The root has learning, benchmark, history and compute plots in PNG and PDF.
- `runs/tank-download/` preserves the Kaggle ZIP and kernel log. `runs/tank-demo.zip` is the independent CPU pilot.
- `runs/tank-screens/` contains desktop and mobile screenshots and two presentation clips. `Tank-Arena.mp4` compares the nine agents and `Turret-tracking.mp4` follows the final Transformer. The combined project archive is `runs/AGON-complete.zip`.

## Reproduce

From a fresh checkout, run `make install` and `make build`. Choose a local pilot or import a complete archive. The server discovers `runs/tank` and then `runs/tank-demo`. Restart it after replacing artifacts.

```bash
make tank-demo
make test
make start
```

For the full private notebook use the authorized Kaggle CLI and your own notebook ID if copying this project. The notebook has no external dataset dependency. The config cell sets steps, seed, test count, device and resume directory. Keep each download in its own new folder. The import refuses to replace a run.

```bash
make tank-notebook
make tank-kaggle
make tank-fetch
make tank-import
make tank-report
```

The importer checks the file inventory, SHA-256 digests, version, model shapes and finite weights, resume consistency, and per-seed scores against aggregate results before activation. Only load archives from a trusted source. The report command checks each featured replay against local inference and audits 400 standard Battle trajectories. The notebook is `notebooks-tank/tank.ipynb`. The Kaggle project is [AGON Tank Arena](https://www.kaggle.com/code/h0neyp0t/agon-tank-arena).

For a local training or recovery test, the following command resumes an existing matching checkpoint or starts a new run. The saved optimizer and random number states restore the update schedule. The simulator and histories restart with fresh episodes. This is not a bitwise continuation.

```bash
.venv/bin/python -c 'from tank.report import experiment; experiment("runs/tank-smoke", 20000, 471, "cpu", resume=True, n=4)'
```

With a full run installed, a running server, Playwright Chromium and FFmpeg, run `make tank-browser`, then `make tank-record`. Set CHROME to a compatible browser executable if necessary. The complete bundle command is `.venv/bin/python -m scripts.bundle` once both games' reports, archives and captures are available.
