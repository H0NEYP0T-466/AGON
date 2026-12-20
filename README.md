# AGON — Memory in Deep Reinforcement Learning

How much does an agent need to remember to win? AGON compares a vanilla RNN, an LSTM and a Transformer in four original games. Watch nine agents face the same scenario at initialization, an intermediate checkpoint and the end of training. Pause on a single decision to inspect the action probabilities.

![Velocity combined race with model standings and next-move probabilities](runs/moves-screens/combined.png)

## Run locally

The repository includes trained policies, recorded replays, evaluation data, figures and videos. Inference runs on CPU. Training is optional.

Use Linux with Python 3.12, uv, GNU Make, g++ with C++17 support, and Node.js 22.12+ with npm.

```bash
git clone https://github.com/H0NEYP0T-466/AGON.git
cd AGON
make install
make build
make start
```

Open [AGON on localhost](http://127.0.0.1:8126). Use `make start PORT=8127` for another port. The first install downloads dependencies and creates the web app’s ZIP downloads from the included files. Run `make archives` to restore missing downloads later.

## Games and recordings

| Game | What the agent learns | Watch | Results |
|---|---|---|---|
| [Velocity](docs/EXPERIMENT.md) | Steer at speed using road sensors | [Race](runs/screens/Velocity.mp4) · [Hard track](runs/screens/Velocity-hard-410048.mp4) | [Track benchmarks](runs/report-466/Results.md) |
| [Tank Arena](docs/TANK.md) | Track a moving target and evade ricochets | [Battle](runs/tank-screens/Tank-Arena.mp4) · [Survival](runs/tank-screens/Survival.mp4) · [Aiming](runs/tank-screens/Turret-tracking.mp4) | [Battle](runs/tank-report/Results.md) · [Survival](runs/tank-report/Survival.md) |
| [Hide & Seek](docs/HIDE.md) | Search for an opponent behind cover or [learn to hide](docs/HIDERS.md) | [Seeker](runs/hide-screens/Hide-and-Seek.mp4) · [Hider](runs/flee-screens/Hider.mp4) | [Seeking](runs/hide-report/Results.md) · [Hiding](runs/flee-report/Results.md) |
| [Sequence Vault](docs/VAULT.md) | Recall ordered symbols after a blank delay | [Vault](runs/vault-screens/Sequence-Vault.mp4) | [Recall tests](runs/vault-report/Results.md) |

## A memory experiment to try

In Sequence Vault, set **8 symbols**, **2 blank ticks** and **From memory**. On 100 held-out codes, the final RNN opened 68 vaults, the LSTM opened 99, the Transformer opened 100, and the memoryless MLP opened 0. Clearing the stored flashes reduced every model to 0 completions. Showing each cue again raised all four to 100. These results use one training seed. The [experiment notes](docs/VAULT.md) explain how the models access memory differently.

![Exact recall by sequence length for four models](runs/vault/benchmark.png)

The main policies use clipped PPO in PyTorch. The MLP provides a current-observation baseline. The [Survival specialist](docs/TANK.md#survival) learns to estimate shell velocity through supervised training. The replay interface uses React, TypeScript and FastAPI.

## Controls

In all four games, choose your settings and press **Run** to apply them together. A **Changes pending** notice identifies the game still on screen. **Discard changes** restores its settings. Shuffling the seed only edits the field. Playback, camera controls, overlays and research filters respond immediately. Selecting a training run or role loads its available options before you press Run.

Open [Sequence Vault](http://127.0.0.1:8126/#vault) to watch agents remember colored shapes, wait through a blank delay and activate shuffled pads. Select **Play** for a human attempt or **Research** for per-position accuracy and exports. See [the rules and training protocol](docs/VAULT.md).

Switch games beside the AGON logo. In [Hide & Seek](http://127.0.0.1:8126/#hide), choose **Seeker** or **Hider** to compare checkpoints, watch a trained hider face a trained seeker or play either role. See the [hider controls and training guide](docs/HIDERS.md). The new 29 × 19 arena has a six-tile sight range and hiders that react to pursuit. Try a long shutter with the Double back hider, then switch to Repeat current frame to test how history affects the result. See the [Hide & Seek guide](docs/HIDE.md).

Open [Tank Arena](http://127.0.0.1:8126/#tank) for Battle against a moving opponent, Survival, head-to-head duels and human play. In Battle the agents can approach, dodge and fire in the same turn. Select a final model to watch its turret follow the predicted target, or switch to aiming at the current position. In Survival, select Shell predictor for trained projectile tracking or Original PPO to replay the earlier agents on the same map. The [Tank Arena guide](docs/TANK.md) covers training, evaluation, the saved models and report files. The original [Velocity](http://127.0.0.1:8126/#velocity) racing demo is still the default.

**Next move** shows the model’s choice for the current replay frame. The Velocity and Tank Arena grids show the selected move and its percentage. Open a tile for the full breakdown, select a car in Combined standings, or switch models in a tank duel. Pause and step through the replay to see how the scores change. The percentages come from the policy’s softmax. Survival’s Shell predictor uses relative safety scores for five moves. These percentages describe action preferences and do not predict the chance of winning.

## Velocity controls

- **Arena** starts on track 466. Use the training run selector in the header to switch between Kaggle GPU (training seed 466) and Kaggle CPU (467). This preserves track and difficulty and resets the middle row to halfway. Press play, scrub or step through the same simulation time across models. The columns compare vanilla RNN, LSTM and Transformer. Each row represents an actual saved checkpoint. Change the middle checkpoint to inspect earlier updates at 100,000-step intervals in a full run. Finished and crashed panels freeze. Click a car's panel to see action probabilities and the critic's estimate. Escape returns to the grid.
- **Rays** toggles all seven road sensors in Grid, individual panels, Combined, Follow and manual Drive. Each line shows the distance measured in that direction at the current decision. The dots mark the measured endpoints. In Combined the lines use the model colors. Select one car in Standings to isolate its rays. Completed agents have no further decisions to display.
- **Grid / Combined** switches between nine separate panels and a shared circuit without resetting the clock. All nine start at exactly the same point. Cars can pass through each other because each replay uses a separate simulation. In Combined, choose the middle checkpoint in Standings, select a car to highlight its full racing line so far, or toggle Labels. Finishers rank by elapsed time, active cars by progress, and retired cars appear last.
- Both views show race time in minutes, seconds and milliseconds. At 1× the replay runs at 18 decisions per second. Speed controls change the playback rate. A car's clock stops at its last decision. Timings use the shared replay clock, independent of how fast the computer runs inference.
- **Follow** zooms in on a highlighted car in Combined. Choose another entry in Standings to change cars. Overview restores the whole circuit. If no car is highlighted, Follow picks the leader, or the final Transformer before the start. The camera and car bodies interpolate between adjacent recorded poses. The physics, results and clock still use the recorded decisions.
- **Early** is a separate 200k local run (seed 468) with every PPO update saved through 100k. Pick an Early entry in the middle checkpoint menu to switch the entire grid to this run, or use the training selector. The header shows the active run and final budget. The original Kaggle archives start at zero and then 100k. Choose a Kaggle run again for the 2M final checkpoints.
- **Drive** uses the same physics. Up accelerates, Down brakes and Left/Right turn. Hold Up while steering to maintain speed. Touch controls support simultaneous presses. Pass the 12 checkpoints clockwise within 320 decisions per lap.
- **Research** compares four models, including a memoryless MLP. Select a metric, checkpoint and difficulty. Download the per-track CSV, aggregate CSV, report figures or the active training ZIP. The chart shows validation and the table shows held-out tests.
- New track seeds range from 0 to 524286. Type a seed or use shuffle, then press **Run**. Hard circuits are narrower and have stronger bends. The first visit to a new circuit computes a real rollout locally. Reload to pick up a newly installed run.

## Laps and training runs

The lap selector in Arena and Drive sets a race length from 1 to 10. For multiple laps the app computes continuous trajectories. Each car carries its speed, steering and observation history across the line. Its clock stops on the last lap, a crash or a timeout. The combined badge follows the leader. The progress bars show total race distance. Training and the Research benchmark still use single laps. Extra laps can take longer to calculate on first load.

The menu selects saved weights. The app runs inference locally on CPU regardless of where training happened. The training seed identifies the experiment. The editable Seed field controls the circuit.

| Menu | Training hardware | Training seed | Decisions per model | What to compare |
|---|---|---:|---:|---|
| Kaggle GPU | Tesla T4 | 466 | 2M | Main experiment |
| Kaggle CPU | Kaggle CPU | 467 | 2M | Second full run with a different seed |
| Local Early | Workstation CPU | 468 | 200k | First 100k at 10k intervals |
| Local Pilot | Workstation CPU | 466 | 100k | Original short demo with a 50k midpoint |

## Optional training and imports

A fresh clone already contains the trained runs. The following commands are for retraining or importing into an empty output directory. Use a separate clone or a new output path to preserve the supplied checkpoints.

The `make demo` command trains all four models for 100,000 decisions each on CPU, evaluates 20 tracks per difficulty and saves runs/demo.zip. It is labeled Pilot. To import a downloaded full archive instead, use a new destination.

```bash
.venv/bin/python -m scripts.import_run /path/to/AGON-Velocity.zip --dest runs/velocity
.venv/bin/python -m scripts.report runs/velocity
```

For the web download button, keep the ZIP adjacent to the run folder under the same basename, e.g. `runs/velocity.zip`, or in the matching download directory described below. The importer verifies the archive inventory, all file checksums, featured weight shapes and final resume counters. Import only your own trusted artifacts. The server selects runs/velocity, then runs/velocity-cpu, then runs/early, then runs/demo. Set `AGON_RUN=runs/velocity-cpu make start` to choose a specific run. Never overwrite a live run. Restart after replacing artifact files to discard cached policies.

## See the first successful laps

On Standard, set the track seed to 360000 and switch to the Early run. Watch the middle checkpoint at 40k, then 80k, then 90k. The Transformer finishes at all three snapshots, the LSTM finishes at the latter two, and the RNN finishes at 90k. This circuit belongs to the validation set. In Research, see how often the same policies finish across all 32 validation circuits. The formal test table uses its own seed range.

The extra CSV at `runs/comparison/100k.csv` contains a local greedy evaluation of the original Kaggle checkpoints on 100 circuits per difficulty. Regenerate with `.venv/bin/python -m scripts.check_100k`. Training budgets change the learning rate schedule, so the Early run should be analyzed separately.

## Reproduce training

```bash
# Local smoke test using an independent output directory
.venv/bin/python -m agon.experiment --root runs/smoke --steps 20000 --n 4
# Reproduce the independent early-learning pilot in a fresh directory
.venv/bin/python -m agon.experiment --root runs/early-new --steps 200000 --seed 468 --n 100 --device cpu
# Full sequential run using this machine's PyTorch
.venv/bin/python -m agon.experiment --root runs/my-run --steps 2000000 --seed 466 --n 100
# Add --resume to the same command after an interruption
```

New notebooks and local runs save every 10,000 decisions through 100,000, then every 100,000 plus halfway and final. The original Kaggle source remains in each archive under source/agon. The budget must be a positive multiple of 20,000 so the midpoint is a complete PPO update. Each checkpoint includes actual weights. The newest resume file also stores optimizer and RNG state. Resuming rolls logs back to a checkpoint, starts fresh episodes and preserves the learning-rate schedule. This is update-boundary recovery. Interrupted and uninterrupted runs can differ.

### Training notebooks

The [Velocity GPU](notebooks/velocity.ipynb), [Velocity CPU](notebooks-cpu/velocity.ipynb), [Tank Arena](notebooks-tank/tank.ipynb), [Survival](notebooks-survival/survival.ipynb), [Seeker](notebooks-hide/hide.ipynb), [Hider](notebooks-flee/hide.ipynb) and [Sequence Vault](notebooks-vault/vault.ipynb) notebooks are included here. Replace the owner and slug in the metadata before submitting to your own Kaggle account. The original hosted runs are private.

- [Velocity PPO](https://www.kaggle.com/code/h0neyp0t/agon-velocity-ppo) uses the device Kaggle assigns, preferring CUDA. The default seed is 466. Its self-contained source is in `notebooks/velocity.ipynb`.
- [Velocity CPU](https://www.kaggle.com/code/h0neyp0t/agon-velocity-cpu) uses seed 467 and four independent worker processes. Its archive includes each worker log and parallel training time. Its manifest elapsed time measures the final resume and packaging stage. Use the worker CSVs or parallel-training-seconds.txt for training duration.
- Each notebook runs offline from its embedded Python sources. No dataset download, hosted model or secret in the notebook. The config cell sets seeds, step count, evaluation size and resume location. The final output is `/kaggle/working/AGON-Velocity.zip`.
- To regenerate after local training code changes, run `make notebook` then `.venv/bin/python scripts/cpu_notebook.py`. Metadata targets the owner's private notebooks. Submitting a new version starts another job and may consume quota.

```bash
# Submit and retrieve the GPU variant
make kaggle
make fetch
make import

# Alternatively submit and retrieve the CPU variant
kaggle kernels push -p notebooks-cpu
bash scripts/fetch-kaggle.sh cpu
.venv/bin/python -m scripts.import_run runs/download-cpu/AGON-Velocity.zip --dest runs/velocity-cpu
.venv/bin/python -m scripts.report runs/velocity-cpu
```

The GPU fetch path is `runs/download/AGON-Velocity.zip`. Keep different versions separate. The local report script measures extra inference and memory experiments without changing the downloaded ZIP.

## Verification

```bash
make test
# With the app already serving, from another terminal
.venv/bin/playwright install chromium
make browser
```

Set CHROME to a local Chromium executable if desired. Screenshots go to runs/screens. Use `cd frontend && npm run dev` for Vite hot reload against the default FastAPI port. Run `make build` before serving production assets.

Read [experiment details](docs/EXPERIMENT.md) for the exact state, reward and evaluation design and [progress](docs/PROGRESS.md) for handoff status. All four games are available.

## Reporting files

The paths below are relative to the project root. The app reads the current runs directly. Numbered folders such as `tank-v3` preserve earlier experiments. Generated ZIPs stay local to avoid duplicating tracked weights.

| Need | Location |
|---|---|
| Sequence Vault | `runs/vault-report/Results.md`, `runs/vault/`, `runs/vault-screens/`, `runs/vault-download/AGON-Vault.zip` |
| Hide & Seek · AI hiders | `runs/flee-report/Results.md`, `runs/flee/`, `runs/flee-screens/`, `runs/flee-download/AGON-Flee.zip` |
| Hide & Seek · AI seekers | `runs/hide-report/Results.md`, `runs/hide/`, `runs/hide-screens/`, `runs/hide-download/AGON-Hide.zip` |
| Tank Arena | `runs/tank-report/Results.md`, `runs/tank/`, `runs/tank-screens/`, `runs/tank-download/AGON-Tank.zip` |
| Results, uncertainty intervals and model efficiency | `runs/report-<seed>/Results.md`, `performance.csv`, `efficiency.csv` |
| History experiment | `runs/report-<seed>/history_check.csv`, `history.png`, `history.pdf` |
| Both runs together | `runs/comparison/final.csv`, `hard-tracks.png` and `hard-tracks.pdf` |
| Slides and live demo | `runs/screens/Velocity.mp4`, `runs/screens/Velocity-hard-410048.mp4` and screenshots. Earlier CPU recordings are in `runs/screens-cpu/` |
| Learning curves, trajectories, benchmarks, PPO, compute | installed run's `plots/` in PNG and PDF |
| Official evaluation | installed run's `summary.csv` and `episodes.csv` |
| Per-model evidence | model folder's `training.csv`, `validation.csv`, `config.json`, numbered `.pt` files, `best.pt`, `resume.pt`, replay JSONs |
| Reproducibility | installed run's `manifest.json` and exact training modules under `source/agon/` |

Run `.venv/bin/python -m scripts.audit runs/velocity-cpu` to validate weights, hashes, replay fidelity and aggregate metrics. For another run replace the directory. To reproduce the report material, run the report command on the active run and serve the app. In a separate terminal run `make browser` and `make record` (Chromium and FFmpeg with libx264 required). Use `.venv/bin/python scripts/record.py --hard-track 410048` to capture the harder example.
