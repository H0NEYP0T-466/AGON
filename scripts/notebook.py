"""Generate the standalone Kaggle notebook from the tested Python sources."""

import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
cells = []


def cell(text, kind="code"):
    entry = {"cell_type": kind, "metadata": {}, "source": text.splitlines(True)}
    if kind == "code":
        entry.update(execution_count=None, outputs=[])
    cells.append(entry)


cell(
    """# AGON / Velocity
Four controllers train from scratch via clipped PPO. RNN, LSTM and Transformer see the most recent eight measurements. The MLP sees only the current one. All use identical racing physics and seven discrete controls.

Run all cells. No dataset or network access required. The cells below materialize the local Python modules. Output is a single checksummed archive containing source, checkpoints, logs, report figures, evaluations and demo trajectories.
""",
    "markdown",
)
cell("""from pathlib import Path
import os, sys, shutil, torch
WORK=Path('/kaggle/working') if Path('/kaggle/working').is_dir() else Path.cwd()
os.chdir(WORK)
sys.path.insert(0,str(WORK))
Path('agon').mkdir(exist_ok=True)
ROOT=WORK/'AGON-Velocity'
STEPS=2_000_000
SEED=466
MODELS=['RNN','LSTM','Transformer','MLP']
TEST_TRACKS=100
DEVICE='cuda' if torch.cuda.is_available() else 'cpu'
RESUME_FROM=None  # optional path to an extracted previous output directory
if RESUME_FROM: shutil.copytree(RESUME_FROM,ROOT,dirs_exist_ok=True)
torch.set_num_threads(1)
print(torch.__version__, DEVICE, torch.cuda.get_device_name() if DEVICE=='cuda' else '')""")
for name in ("__init__", "velocity", "policy", "train", "experiment"):
    file = "agon/" + name + ".py"
    cell("%%writefile " + file + "\n" + (root / file).read_text() + "\n")
cell("""from agon.experiment import experiment
from contextlib import redirect_stdout
class Tee:
    def __init__(self,*outputs): self.outputs=outputs
    def write(self,msg):
        for stream in self.outputs: stream.write(msg)
        return len(msg)
    def flush(self):
        for stream in self.outputs: stream.flush()
ROOT.mkdir(exist_ok=True)
with (ROOT/'training.log').open('a',buffering=1) as log, redirect_stdout(Tee(sys.stdout,log)):
    output=experiment(ROOT,STEPS,SEED,MODELS,TEST_TRACKS,DEVICE,bool(RESUME_FROM))
print(output)""")
cell("""import pandas as pd
from IPython.display import display, Image
display(pd.read_csv(ROOT/'summary.csv'))
for plot in ('validation','benchmark','trajectories','learning','ppo','compute'):
    display(Image(filename=str(ROOT/'plots'/f'{plot}.png'),width=980))""")
nb = {
    "nbformat": 4,
    "nbformat_minor": 4,
    "cells": cells,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        }
    },
}
(root / "notebooks/velocity.ipynb").write_text(json.dumps(nb, indent=1))
