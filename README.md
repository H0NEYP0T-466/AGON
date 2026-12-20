<p align="center">
  <img src="docs/media/agon.svg" width="100%" alt="AGON — Deep reinforcement learning with RNNs, LSTMs and Transformers">
</p>

<h1 align="center">How much memory does it take to win?</h1>

<p align="center">
  AGON pits an RNN, an LSTM and a Transformer against the same four games. Compare three stages of training, pause on any decision or take the controls yourself.
</p>

<p align="center">
  <a href="docs/AGON-Project-Documentation.pdf"><b>Project report (PDF)</b></a> ·
  <a href="#presentation"><b>Slides</b></a> ·
  <a href="#watch-the-games"><b>Videos</b></a> ·
  <a href="#run-locally"><b>Setup</b></a> ·
  <a href="#test-their-memory"><b>Experiments</b></a> ·
  <a href="#training-and-results"><b>Results</b></a>
</p>

## Watch the games

<table>
<tr>
<td width="50%" valign="top">
<a href="https://cdn.jsdelivr.net/gh/H0NEYP0T-466/AGON@acd0151527e7d887f5004ec7beac246ddd54eb4e/docs/media/velocity.mp4"><img src="docs/media/velocity.gif" width="100%" alt="Watch Velocity. Nine cars share a circuit while racing independently."></a>
<br>
<b>Velocity</b><br>
<a href="https://cdn.jsdelivr.net/gh/H0NEYP0T-466/AGON@acd0151527e7d887f5004ec7beac246ddd54eb4e/docs/media/velocity.mp4">▶ Play 0:18</a> · <a href="docs/media/velocity.mp4?raw=true">MP4</a>
<br>
Nine cars share the track. Ride along with the final Transformer.
</td>
<td width="50%" valign="top">
<a href="https://cdn.jsdelivr.net/gh/H0NEYP0T-466/AGON@acd0151527e7d887f5004ec7beac246ddd54eb4e/docs/media/tank.mp4"><img src="docs/media/tank.gif" width="100%" alt="Watch Tank Arena. The turret tracks a moving opponent while the tank dodges orange shells."></a>
<br>
<b>Tank Arena</b><br>
<a href="https://cdn.jsdelivr.net/gh/H0NEYP0T-466/AGON@acd0151527e7d887f5004ec7beac246ddd54eb4e/docs/media/tank.mp4">▶ Play 0:08</a> · <a href="docs/media/tank.mp4?raw=true">MP4</a>
<br>
Watch the turret aim ahead of the target as the tank dodges incoming fire.
</td>
</tr>
<tr>
<td width="50%" valign="top">
<a href="https://cdn.jsdelivr.net/gh/H0NEYP0T-466/AGON@acd0151527e7d887f5004ec7beac246ddd54eb4e/docs/media/hide.mp4"><img src="docs/media/hide.gif" width="100%" alt="Watch Hide and Seek. A blue seeker follows an orange hider through a warehouse with limited sight."></a>
<br>
<b>Hide &amp; Seek</b><br>
<a href="https://cdn.jsdelivr.net/gh/H0NEYP0T-466/AGON@acd0151527e7d887f5004ec7beac246ddd54eb4e/docs/media/hide.mp4">▶ Play 0:10</a> · <a href="docs/media/hide.mp4?raw=true">MP4</a>
<br>
You see the whole map. The seeker sees only six tiles ahead.
</td>
<td width="50%" valign="top">
<a href="https://cdn.jsdelivr.net/gh/H0NEYP0T-466/AGON@acd0151527e7d887f5004ec7beac246ddd54eb4e/docs/media/vault.mp4"><img src="docs/media/vault.gif" width="100%" alt="Watch Sequence Vault. The center flashes eight shapes and a white runner repeats them on shuffled pads."></a>
<br>
<b>Sequence Vault</b><br>
<a href="https://cdn.jsdelivr.net/gh/H0NEYP0T-466/AGON@acd0151527e7d887f5004ec7beac246ddd54eb4e/docs/media/vault.mp4">▶ Play 0:16</a> · <a href="docs/media/vault.mp4?raw=true">MP4</a>
<br>
Watch eight flashes. Can you call the next pad before the agent moves?
</td>
</tr>
</table>

<details>
<summary><b>More recordings</b> · Checkpoint grids, hard tracks, survival and both sides of the chase</summary>

| Game | Compare checkpoints | Other views |
|---|---|---|
| Velocity | [Training grid](runs/screens/Velocity.mp4) | [Hard track 410048](runs/screens/Velocity-hard-410048.mp4) · [CPU run](runs/screens-cpu/Velocity.mp4) |
| Tank Arena | [Battle](runs/tank-screens/Tank-Arena.mp4) | [Survival](runs/tank-screens/Survival.mp4) · [Turret tracking](runs/tank-screens/Turret-tracking.mp4) |
| Hide & Seek | [Seekers](runs/hide-screens/Hide-and-Seek.mp4) | [Hiders](runs/flee-screens/Hider.mp4) |
| Sequence Vault | [All nine agents](runs/vault-screens/Sequence-Vault.mp4) | [Inspect a decision](runs/vault-screens/inspect.png) |

</details>

## Presentation

The 23 slides compare the models’ decisions in all four games. Slide 8 shows the Velocity car in 3D. On slide 20, watch the [RNN’s seventh press](docs/media/vault-rnn-480000.mp4?raw=true) at 14 seconds to see how one mistake locks the vault.

| Download | How to present |
|---|---|
| [Animated PowerPoint](docs/AGON-Animated.pptx?raw=true) | Start Slide Show and click each video to play it. |
| [LibreOffice edition](docs/AGON-Animated-LibreOffice.pptx?raw=true) | Press F5. All four game replays loop automatically. |
| [Original PowerPoint](docs/AGON.pptx?raw=true) | Use the smaller deck with still diagrams and embedded videos. |

[Animated car model (GLB)](docs/media/AGON-Racing-Car-Animated.glb?raw=true) · [360° car preview (MP4)](docs/media/AGON-Turntable.mp4?raw=true)

## Run locally

The trained weights ship with the repository. All four games run on CPU. You can play, change seeds and compare checkpoints without a GPU or a Kaggle account.

On Linux, install Python 3.12, uv, GNU Make, g++ with C++17 support, Node.js 22.12+ and npm.

```bash
git clone https://github.com/H0NEYP0T-466/AGON.git
cd AGON
make install
make build
make start
```

Open **[localhost:8126](http://127.0.0.1:8126)**. Pick a game, set the seed and difficulty, then press **Run** to apply your changes together. The first install also rebuilds the downloadable training archives.

[Controls and setup](docs/GUIDE.md) · [Quick commands](run_commands.txt) · [Run the tests](docs/GUIDE.md#verification)

## Test their memory

### Can a rookie beat its future self?

In **Velocity**, choose **Kaggle GPU**, **Hard**, seed **410048** and the **100k** middle checkpoint. Press **Run** and switch to **Combined**. The RNN at 100k finishes the lap. Its final version crashes after gate six.

Across the same 100 hard tracks, that RNN improved from [40 finishes at 100k](runs/comparison/100k.csv) to [85 at 2M](runs/report-466/Results.md). Training made the policy more reliable overall, even as it lost this particular race.

### What if the last eight frames are identical?

In **Hide & Seek**, select **Seeker** and a **10-tick** shutter delay. Run once with **8-frame history**, then repeat the same seed with **Repeat current frame**. The agent now receives eight copies of its latest observation at each decision.

The final Transformer tagged **100 of 100** hiders with history and **8 of 100** with repeated frames on the [same test maps](runs/hide-report/Results.md). When you watch the replay, switch from **Spectator** to **Seeker view** to see when the target disappears.

### How long can a model hold a code?

In **Sequence Vault**, one missed press locks the vault. At eight symbols, the RNN hit **95.75%** of individual pads correctly but opened only **68 of 100** vaults.

**Vaults opened per 100 codes** · From memory · Two blank ticks · Final checkpoints

[![For 3, 5, 8, 12 and 16 symbols, RNN opened 100, 100, 68, 1, 0 vaults. LSTM opened 100, 100, 99, 44, 3. Transformer opened 100, 100, 100, 60, 3. MLP opened zero at every length.](docs/media/recall.svg)](runs/vault-report/Results.md)

At eight symbols, clearing memory dropped all four models to **0/100**. Showing the current cue brought every model to **100/100**. The Transformer can attend to earlier flashes directly, while the recurrent models must carry them through the delay. This experiment used one training seed, so the one-code gap between LSTM and Transformer is too small to declare a winner.

[Recall protocol](docs/VAULT.md) · [Test episodes](runs/vault/episodes.csv) · [Results by length and delay](runs/vault/summary.csv)

## Training and results

The games generate training data as agents play. At each decision, a policy reads numeric observations, chooses an action and receives a reward. **PyTorch** trains the main policies with clipped **Proximal Policy Optimization (PPO)**. The **MLP** baseline sees only the current observation.

In Tank Arena, a separate network predicts target motion. A controller uses that prediction to turn the turret. Survival also has a supervised shell predictor, which you can compare with the original PPO agents on the same map.

| Game guide | Training | Results |
|---|---|---|
| [Velocity](docs/EXPERIMENT.md) | [GPU](notebooks/velocity.ipynb) · [CPU](notebooks-cpu/velocity.ipynb) | [Seed 466](runs/report-466/Results.md) · [Seed 467](runs/report-467/Results.md) |
| [Tank Arena](docs/TANK.md) | [Battle](notebooks-tank/tank.ipynb) · [Survival](notebooks-survival/survival.ipynb) | [Battle](runs/tank-report/Results.md) · [Survival](runs/tank-report/Survival.md) |
| [Seek](docs/HIDE.md) · [Hide](docs/HIDERS.md) | [Seeker](notebooks-hide/hide.ipynb) · [Hider](notebooks-flee/hide.ipynb) | [Tags](runs/hide-report/Results.md) · [Escapes](runs/flee-report/Results.md) |
| [Sequence Vault](docs/VAULT.md) | [Vault](notebooks-vault/vault.ipynb) | [Exact recall](runs/vault-report/Results.md) |

Each training link opens a self-contained Kaggle notebook.

The [FastAPI backend](backend/app.py) runs local simulations. The [React and TypeScript interface](frontend/src) synchronizes the replays. Pause and select an agent to inspect its next move. The percentages show the policy's action preferences. The shell predictor displays relative safety scores instead.

[Reproduce training](docs/GUIDE.md#training-notebooks) · [Find plots, logs and weights](docs/GUIDE.md#reporting-files) · [Development log](docs/PROGRESS.md)
