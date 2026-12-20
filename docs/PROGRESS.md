# AGON development log

All four games are complete. This log records earlier iterations in chronological order. See the [README](../README.md) for current controls and setup.

## Velocity verification

- The simulator, policy networks, PPO, validation, evaluation and packaging live in `agon/`. The two standalone notebooks in `notebooks/` and `notebooks-cpu/` embed these training modules. Each archive preserves the source used on Kaggle.
- FastAPI in `backend/app.py` serves the React, TypeScript and PixiJS build in `frontend/`. The API serves named runs, computes fresh replay trajectories for new tracks and accepts manual steering over a local WebSocket. The run selector defaults to the T4 experiment.
- Both private Kaggle jobs completed. Each trained a vanilla RNN, an LSTM, a Transformer and a memoryless MLP for 2,000,000 simulation decisions each. Across both runs there are 16 million training decisions, 168 numbered weight files and 4,800 held-out evaluation episodes. These include repeated evaluations of the same layouts at different checkpoints.
- Tests in `tests/test_velocity.py` cover the simulator, gates, reversing, timeout, network history, gradients, advantages, recovery, both notebook sources, run routing and keyboard driving. All 15 passed. Starlette issued a test client deprecation warning about httpx. The frontend production build and TypeScript checks passed. Chromium tested the nine replays, inspection, timeline, switching runs, difficulty, CSV and ZIP exports, driving and phone layout.

## Completed experiments

| Private Kaggle job | Seed | Local run | Timing |
|---|---:|---|---|
| h0neyp0t/agon-velocity-ppo v2 | 466 | runs/velocity | 383.1 seconds in the T4 experiment |
| h0neyp0t/agon-velocity-cpu | 467 | runs/velocity-cpu | 550.5 seconds for four parallel CPU training workers |

The first GPU attempt encountered a validation issue. The corrected full run supersedes it. The CPU job provided a second run while the GPU submission queued. Durations exclude the queue. The CPU worker timer excludes final evaluation and packaging. See the Kaggle logs in `runs/download/` and `runs/download-cpu/` beside the original archives, both named AGON-Velocity.zip.

| Final checkpoint | Standard, both runs | Hard, 466 | Hard, 467 |
|---|---:|---:|---:|
| RNN | 100/100 | 85/100 | 99/100 |
| LSTM | 100/100 | 77/100 | 97/100 |
| Transformer | 100/100 | 98/100 | 99/100 |
| MLP | 100/100 | 92/100 | 97/100 |

Each column uses matched test seeds 410000–410099. Standard tracks show a ceiling effect. Training seed, hardware and parallelism changed together. Two runs give limited evidence about the stability of a ranking. A third or larger set of runs on fixed hardware would strengthen comparisons. No such jobs are pending.

## A short demonstration

1. Open Arena on the CUDA run. The rows are checkpoints at zero, one million and two million decisions. At each decision the agent sees 14 numbers. PPO uses reward and the critic's estimate to learn which sampled actions to make more likely. The simulator generates experience directly.
2. Select Hard and enter track 410048. Scrub to decision 85. The final RNN and LSTM have crashed after six gates. The final Transformer finishes at decision 155. The halfway RNN completes this circuit, illustrating that a later checkpoint can regress. Switch to CPU seed 467 on the same circuit. All three final cars finish. This track was picked to illustrate contrasting outcomes. Use the full table to discuss frequency.
3. Explain the model comparison. With eight observations, the RNN repeatedly updates a hidden state, the LSTM gates updates to a cell state and the Transformer uses the latest observation to attend over the available window. The MLP gets the latest observation alone. Current heading, speed, steering, bends and distances already explain much of the task.
4. Show `runs/comparison/hard-tracks.png` and both reports in `runs/report-466/` and `runs/report-467/`. On 100 additional hard tracks, replacing all eight frames with copies of the latest frame reduced RNN completions by 40 in the first run and 2 in the second. The MLP stayed unchanged. Repeated frames also change the input distribution, so the check measures sensitivity to missing history. It cannot establish that a given architecture needs memory to drive.

## Commands and artifacts

The following commands describe the successful workflow from the AGON root. Both remote submissions and imports are already complete. Preserve the downloads and use new destinations for any future jobs.

```bash
make build
make test
make notebook
.venv/bin/python scripts/cpu_notebook.py
kaggle kernels push -p notebooks
kaggle kernels push -p notebooks-cpu
bash scripts/fetch-kaggle.sh
bash scripts/fetch-kaggle.sh cpu
.venv/bin/python -m scripts.import_run runs/download/AGON-Velocity.zip --dest runs/velocity
.venv/bin/python -m scripts.import_run runs/download-cpu/AGON-Velocity.zip --dest runs/velocity-cpu
.venv/bin/python -m scripts.audit runs/velocity
.venv/bin/python -m scripts.audit runs/velocity-cpu
.venv/bin/python -m scripts.report runs/velocity
.venv/bin/python -m scripts.report runs/velocity-cpu
.venv/bin/python -m scripts.comparison
make start
```

In a second terminal, with the server on 8126 and Chromium available, the presentation checks and packaging use the commands below. The earlier CPU footage is retained in `runs/screens-cpu/`. The current captures are in `runs/screens/`. The complete bundle is `runs/AGON-Velocity-complete.zip`. It excludes dependency caches, local training pilots and editor files.

```bash
export CHROME=$HOME/.cache/ms-playwright/chromium_headless_shell-1243/chrome-headless-shell-linux64/chrome-headless-shell
make browser
make record
.venv/bin/python scripts/record.py --hard-track 410048
.venv/bin/python -m scripts.bundle
```

Both audits loaded every numbered checkpoint and checked training logs, 24 demonstration replays in total, aggregate test metrics and 279 manifest file hashes. After extraction run `sha256sum -c SHA256SUMS` in the extracted AGON directory. The app starts with `make start` on the prepared workstation. A fresh installation requires `make install` and `make build` first.


## Combined Arena update · 20 December 2026

The Arena now has Grid and Combined views. The latter draws a single track with nine cars and non-interacting trajectories. See `frontend/src/combined.tsx` for the map, live standings and shared time formatting, `frontend/src/combined.css` for the layout, `frontend/src/track.tsx` for shared road geometry and `frontend/src/main.tsx` for playback. The FastAPI contract, simulator, training runs and weights are unchanged.

Use the T4 run on Hard 410048 with Middle set to 100k. At frame 90 the replay reads 00:05.000. The final RNN clock froze at 00:04.500 on frame 81. RNN-100k completes its lap on frame 154 at 00:08.556. The browser test in `scripts/browser.py` checks these times, switching views, highlighting and phone layout. Rebuild with `make build`, verify with `make browser` and regenerate the ZIP using `.venv/bin/python -m scripts.bundle`. See `runs/screens/combined.png` and `runs/screens/highlight.png` for the new presentation images. The earlier grid recordings predate the timer update.

## Combined race visuals and early checkpoints · 20 December 2026

The two original full experiments start at zero and save every 100k. The local pilot had a 50k snapshot. For a closer look at early behavior, the new Local CPU run uses seed 468 and 200,000 decisions per model. It has 12 numbered checkpoints per model, saving every 10k from zero through 100k and then 200k. All four models ran to completion (437.4 seconds through training and assessment). The run is installed in `runs/early`, with the training log and checksummed ZIP alongside it. There was no further Kaggle submission.

Choose Early in the training selector or pick a low step under the Early group of the middle checkpoint menu. This switches all nine cars together so no trajectories are mixed across experiments. The shorter learning rate and entropy schedules and different seed matter when interpreting this run. A validated example is Standard 360000. The table below counts complete validation laps out of 32 layouts, not the held-out test set.

| Step | RNN | LSTM | Transformer | MLP |
|---|---:|---:|---:|---:|
| 30k | 0 | 0 | 3 | 8 |
| 40k | 0 | 0 | 30 | 0 |
| 50k | 0 | 0 | 31 | 29 |
| 70k | 0 | 0 | 32 | 32 |
| 80k | 6 | 32 | 32 | 32 |
| 90k | 32 | 31 | 32 | 32 |
| 100k | 32 | 32 | 32 | 32 |

For the original Kaggle runs, `runs/comparison/100k.csv` records a separate local evaluation of the saved 100k policies. Each figure below counts finishes out of 100 test tracks.

| Training seed | Test | RNN | LSTM | Transformer | MLP |
|---|---|---:|---:|---:|---:|
| 466 | Standard | 100 | 100 | 100 | 100 |
| 466 | Hard | 40 | 85 | 90 | 88 |
| 467 | Standard | 96 | 100 | 100 | 100 |
| 467 | Hard | 79 | 68 | 91 | 97 |

The local visualization uses `frontend/src/motorsport.ts` and `combined.tsx` for deterministic terrain, detailed circuit rendering, race numbers, a follow camera and interpolation between saved positions. Geometry and recorded decisions remain authoritative. The updated `agon/train.py` and `agon/experiment.py` save early checkpoints and list them in the manifest for new runs. The backend checks the files shared by the three race models, including legacy archives. The notebooks have been regenerated. To recreate the old training code, use the embedded sources in the original downloaded archives.

Commands used for the additional run and checks follow. Choose a new root if rerunning training.

```bash
make notebook
.venv/bin/python scripts/cpu_notebook.py
.venv/bin/python -u -m agon.experiment --root runs/early --steps 200000 --seed 468 --n 100 --device cpu > runs/early.log 2>&1
.venv/bin/python -m scripts.check_100k
.venv/bin/python -m scripts.audit runs/early
make test
make build
make browser
.venv/bin/python -m scripts.bundle
```

The audit verified 100 digests, 48 numbered checkpoints, 12 replays and 2,400 held-out episodes. The 16 Python tests and TypeScript checks passed. Keep the next game on hold for approval.

## Multi-lap races · 20 December 2026

Arena and Drive now accept 1–10 laps. The simulation preserves momentum and policy history between laps and grants 320 decisions per lap. A crash ends the race. The original single-lap Research results and downloaded weights are unchanged. The header names the four saved experiments by training hardware or purpose and budget. The bundle also includes the original local pilot.

Updated agon/velocity.py, agon/train.py, the embedded notebooks, backend/app.py, frontend/src, tests/test_velocity.py, scripts/laps_browser.py and scripts/bundle.py. Ran make notebook, the CPU notebook generator, make test, make build and the Playwright script scripts/laps_browser.py. All 19 Python tests passed. The final Transformer from Kaggle GPU crossed 36 gates on Standard 466 in 410 decisions. Sending those actions through the Drive WebSocket matched every recorded frame. Chromium verified both layouts, the active lap, the finish, mobile controls, 10-lap Drive setup and the single-lap benchmark. No additional training was required.

## Tank Arena · 20 December 2026

Velocity was approved. Game 2 now runs at `/#tank`. The next game requires approval. See [Tank Arena](TANK.md) and `runs/tank-report/Results.md`. The server starts with `make start` on the prepared workstation. A fresh checkout needs g++, the documented install and build, and either a training archive or the demo.

The shared PPO implementation now accepts the observation width and action count of each game, plus a configurable minibatch. Both Velocity notebooks were regenerated. New work lives in `tank/`, `backend/tanks.py`, the frontend game selector and Tank Arena components, `notebooks-tank/`, `scripts/` and `tests/`. The arena uses hull-aligned shots, one-hit elimination, a finite lifetime and five projectile substeps per decision. Read the matching native source in each export before comparing versions.

- Private Kaggle notebook `h0neyp0t/agon-tank-arena` v1 trained 4M decisions per architecture on seed 470. The reward allowed a no-fire strategy. All 600 tournament games were draws. The original notebook, T4 output ZIP and log are retained in `runs/tank-v2/`.
- A local pilot tested revised aiming and firing incentives. Kaggle notebook v2 uses environment tank-3 and includes the rotated viewpoint for the second player. The run finished on a Tesla T4 with the same seed and 4M decisions per architecture. All four training loops took 315.3 seconds together. No remote job remains active. The 100k CPU demo uses the revised code and seed 469.
- Imported 265 files from the revised Kaggle ZIP. Verified 200 numbered policies, terminal resume weights, 6,400 benchmark rows, 600 duels and 24 featured recordings. On 100 fresh standard maps the Transformer survived 66 rounds and the MLP won 34 battles. Training randomness is represented by only one full seed. The right tank won 448 of the 600 tournament matches. Compare both starting positions together.
- The complete regression run passed 33 Python tests and the TypeScript check. Starlette warns about its httpx test client. The production build passed. Playwright covered the two game routes, first and later checkpoints, the replay inspector, live manual shots against a trained opponent, downloads, Research, mobile layout, side swapping and Velocity's multi-lap controls. The presentation recording is `runs/tank-screens/Tank-Arena.mp4`.

Key commands are `make tank-demo`, `make tank-kaggle`, `make tank-fetch`, `make tank-import`, `make tank-report`, `make test`, `make build`, `make start`, `make tank-browser`, `make tank-record` and `.venv/bin/python -m scripts.bundle`. Use a fresh destination for new exports. The joint archive is `runs/AGON-complete.zip`. The older Velocity-only ZIP remains intact.

## Moving opponent and return fire · 20 December 2026

Fezan requested a moving adversary and agents that dodge and fight back in the same game. Tank Arena now opens on Battle and Moving tank. The previous fixed-opponent deployment is archived under `runs/tank-v3/`. Its earlier summary above is historical. Use `runs/tank-report/Results.md` for the current environment.

The current private Kaggle notebook version 3 uses environment tank-4. All four policies were retrained from scratch for 4M decisions each on a Tesla T4 in 349.6 seconds combined, excluding queue, final evaluation and packaging. A new 100k local pilot is also installed. The four extra commands enable strafing and simultaneous fire. The training mix is approximately 75% Battle. Reward shaping uses projected clearance while the policy still has to infer projectile motion. The opponent follows a seeded patrol and aims at the agent. A stationary opponent remains optional in Arena and Play. Both duelists now begin with equal absolute aiming error and ready cannons.

The default seed 476 illustrates all three models dodging and returning fire. It was selected from a demonstration pool and is separate from the test fixtures. The updated report command audits 400 individual standard battles on seeds 480000–480099. All four final models fired while moving on every one of their 100 maps. Win counts were RNN 82, LSTM 73, Transformer 83 and MLP 82. The dodge counter tracks shells that pass through a vacated position after launch. A stricter last-second measure is in the CSV. These checks establish observed movement and firing, not intent. The optional Survival mode is weaker, especially for RNN. This run is a single training seed.

All 39 Python tests passed, plus TypeScript and the production build. The physics fixture includes a shot that hits a stationary tank in one replay and is avoided by a winning lateral countershot in another. All 24 saved featured replays matched CPU inference. The raw download, notebook, local evidence, video and joint ZIP use the paths in docs/TANK.md. Keep Hide & Seek on hold.

## Independent turret and close combat · 20 December 2026

The active environment is tank-5 from private Kaggle notebook version 4. The tank-4 run described above is archived under `runs/tank-v4/`. All four models trained from scratch for 4M decisions each on a Tesla T4 with seed 470. The four training loops including validation took 406 seconds combined. The matching local pilot trained for 100k decisions per model. The new policy has 40 inputs per frame and 13 commands. PPO controls driving and firing. A second network of each architecture predicts motion from observations. A speed-limited controller turns the turret toward the forecast. Training now rewards getting close and winning by direct fire. See `docs/TANK.md` for details.

The default demonstration uses seed 466. It shows three direct wins at close range against a moving opponent. For the independent 100-map Standard check on seeds 480000–480099, RNN, LSTM, Transformer and MLP had 86, 90, 88 and 94 wins respectively. Each winning shot was direct and launched from within 165 units. When the same weights aimed at the current position the win counts were 65, 65, 47 and 75. Accuracy with prediction was 86.9%, 91.0%, 45.9% and 68.1%. The MLP led Standard and fell to 44 wins on Hard. The three sequence models won 62, 78 and 78 on Hard. Survival remains weak with at most six successes per 100 fresh Standard maps. The experiment uses one training seed and a scripted patrol. See `runs/tank-report/Results.md` and `targeting.csv` for all settings.

The importer verified 266 files. All 24 recorded matches reproduced the saved actions exactly. The largest observed difference between CPU and Kaggle frame fields was 0.00001526. Floating-point replay checks tolerate up to 0.000031 absolute error. Discrete state and policy actions must agree exactly. All 42 Python tests, TypeScript, production build and desktop and mobile browser checks passed. Presentation videos are in `runs/tank-screens/`. The next game remains on hold.

## Survival specialists and replay restart · 20 December 2026

Selecting a separate model restarts its own playback from zero. Previously the LSTM and Transformer inherited a paused clock at tick 47 when the RNN finished on seed 466. Chromium tests exercise switching after a match ends and restarting the same running match in both modes.

The separate private Survival notebook trained on a Tesla T4 using four million generated shell tracks per architecture. The active Kaggle run offers Shell predictor by default in Survival and retains Original PPO for comparison. Battle uses the same weights and simulation as before. The specialist learns motion and uses a shared movement controller. The importer verified 220 files including 200 numbered checkpoints and checked 2,800 evaluations. See docs/TANK.md for the design, evaluation and reproduction commands.

On 100 fresh maps per difficulty the sequence models all survived every Standard match. RNN survived 97 Hard matches, LSTM 92 and Transformer 95. The single-frame MLP survived 41 Standard and 19 Hard matches. All 45 tests, type checks, production build and browser tests passed.

## Survival settings and Velocity sensors · 20 December 2026

Arena and Play now allow 12–60 second Survival rounds with the original fire cadence or a chosen number of enemy shots per 12 seconds. The replay cache, recorded configuration, live game and simulation use the selected duration and cadence. Battle and the published benchmarks keep the original settings. The 800 default Survival games and their summary reproduced the previous CSVs byte for byte. Both Tank notebooks include the optional simulator arguments. The original Survival training export is recognized by its exact manifest digest.

Velocity's Rays toggle covers all seven readings in the grid, detail panels, Combined, Follow and manual Drive. Grid and Combined use saved model inputs. Live Drive streams the corresponding observation alongside each frame. See scripts/controls_browser.py for UI checks.

## Hide & Seek · 20 December 2026

The private Kaggle notebook h0neyp0t/agon-hide-and-seek v1 trained RNN, LSTM, Transformer and a memoryless MLP as seekers for 5M PPO decisions each. The T4 run took 352.47 seconds for the training loops including validation. The first local development pilot tended to walk into walls. The production policies mask moves blocked by adjacent wall readings. The revised local 100k pilot is available in the run picker.

The importer verified 298 files, including 240 numbered checkpoints, 24 saved replays and 3,600 benchmark rows. All three sequence policies captured every tested hider at both shutter delays. The MLP caught 100 of 100 and 94 of 100. See runs/hide-report/Results.md for the second evaluation on fresh maps, opening-sighting intervention, uncertainty and runtime. These runs use one training seed per budget.

The third route is /#hide. The app supports comparison, spectator and restricted views, a history control, checkpoint inspection, manual play and Research. All 53 Python tests passed, including same-seed manual replay and exact CPU training continuation after a simulated interruption. Browser checks covered all three routes, mobile and desktop, controls and downloads. The presentation clip lives in runs/hide-screens/Hide-and-Seek.mp4.

## Hide & Seek v2 · 20 December 2026

The larger 29 × 19 environment (hide-2) replaces hide-1. The camera and simulator use a six-tile 90° field of view. Hiders interrupt their plans to evade nearby seekers. The round limit is now 96 moves. The primary notebook's second private Kaggle run trained all four seekers for 5M decisions each. Training and validation took 395.61 seconds on a Tesla T4. The importer verified 298 files. The first version's notebook, download and secondary report are preserved under runs/hide-v1.

On 100 paired long-shutter layouts, the RNN, LSTM, Transformer and MLP scored 90, 97, 100 and 78 captures respectively. The fresh-map audit in runs/hide-report/chases.csv covers 600 individual replays at both delays. Across 14,223 hider moves, none entered tag range. All 4,701 evasive moves increased distance to the seeker. These measurements use the three final sequence policies with normal observation history. Hiders follow scripts and use a local proximity rule. Their paths react to the seeker, so each policy faces the same initial conditions and may see different escape trajectories.

Try seed 410005, Double back, Long · 10 ticks, Kaggle · 5M, 8-frame history. In the live API the RNN timed out, LSTM tagged at tick 55 and Transformer at tick 40. See docs/HIDE.md for the manual route that triggers a retreat.

## Trained hiders · 20 December 2026

Hide & Seek now has Seeker and Hider controls in Arena, Play and Research. The hider uses a separate 21-feature observation and PPO checkpoint, while the original seeker retains its 19 features. Hiders train against scripted Scout, Tracker and Hunter opponents. The UI can also load any final sequence seeker for a match between independently trained policies. See docs/HIDERS.md.

The private notebook h0neyp0t/agon-hider ran twice on a Tesla T4 with 5M decisions per architecture per run. The first trial took 336.37 seconds. The revised run took 350.08 seconds, including validation. The first run is archived under runs/flee-v1. The revised training introduces varied starts, a training-only exploration reward, a reversal penalty and higher initial entropy. The rules used for evaluation are unchanged. The new archive contains 300 verified files.

On 100 additional layouts with a ten-tick shutter and seeded scripted opponents, the RNN, LSTM, Transformer and MLP hiders escaped 81, 0, 86 and 49 times. The LSTM survived 69.2 ticks on average, up from 47.3. Against a trained Transformer seeker on a separate set of 100 maps, those same hiders escaped 43, 44, 53 and 52 times. The research view includes untrained controls. The detailed report lives in runs/flee-report/Results.md. Seed 466 with a ten-tick shutter and Transformer · Final as the seeker shows the final RNN and Transformer hiders surviving the round, while the LSTM is caught on tick 26.

The final suite passed 63 tests and TypeScript checks. The browser checks covered the role selector, live play, neural replay export, research downloads and mobile layouts. The recorded 18-second Transformer pursuit is in runs/flee-screens/Hider.mp4.

## Game 4 · Sequence Vault

Hide & Seek was approved. [Sequence Vault](VAULT.md) is now available at `/#vault`. Private Kaggle version 1 trained all four models for 3M decisions apiece. The importer verified 158 files and reproduced the saved replay actions and per-position accuracy across 24,000 evaluation episodes. Use the 200k local run only for short-code demonstrations. The full run, original ZIP, console log and [report](../runs/vault-report/Results.md) are in the handoff archive.
