"""Self-contained private training notebook without external datasets."""

import json
import sys
from pathlib import Path

from hide.report import SOURCES

hiding = "--hider" in sys.argv
out = Path("notebooks-flee" if hiding else "notebooks-hide")
out.mkdir(exist_ok=True)
cells = []


def cell(text, markdown=False):
    if hiding:
        text = text.replace("AGON-Hide", "AGON-Flee").replace(
            "experiment(root,device,resume=bool(resume_from))",
            "experiment(root,device,seed=473,hiding=True,resume=bool(resume_from))",
        )
        if markdown:
            text = """# AGON / Hider policies
Train RNN, LSTM, Transformer and MLP hiders from scratch for five million PPO decisions each. About half of training episodes begin mid-chase. A training-only bonus rewards exploring new tiles and discourages reversals. Evaluation always uses the standard starting positions and reward. Survive 96 ticks against seekers that navigate to the most recent sighting or periodic beacon. Inputs include a six-tile sight cone, movement, wall sensors and local footstep bearings. Test on 100 held-out layouts at two shutter delays with normal and repeated observations. The ZIP contains weights, data, logs, replays, training source and plots."""
    data = {
        "cell_type": "markdown" if markdown else "code",
        "metadata": {},
        "source": text.splitlines(True),
    }
    if not markdown:
        if not text.startswith("%%"):
            compile(text, "notebook", "exec")
        data.update(execution_count=None, outputs=[])
    cells.append(data)


cell(
    """# AGON / Hide & Seek
Train a seeker against three reactive scripted hiders in a 29 × 19 arena with a six-tile, 90-degree view. All architectures use clipped PPO with five million decisions per model. The actors and critics receive only visible target coordinates, local sensors, self pose, motion and time. Paired tests use identical maps with 2 and 10 ticks of occlusion, plus repeated-frame controls. The saved ZIP includes all sources and report data.""",
    True,
)
cell("""import os,sys,torch,shutil
from pathlib import Path
work=Path('/kaggle/working')
os.chdir(work)
sys.path.insert(0,str(work))
for name in ('agon','hide'): Path(name).mkdir(exist_ok=True)
root=work/'AGON-Hide'
device='cuda' if torch.cuda.is_available() else 'cpu'
resume_from=None
if resume_from:shutil.copytree(resume_from,root,dirs_exist_ok=True)
print(device,torch.__version__)
""")
for name in SOURCES:
    cell("%%writefile " + name + "\n" + Path(name).read_text() + "\n")
cell("""from hide.report import experiment
experiment(root,device,resume=bool(resume_from))
from IPython.display import display,Image
import pandas as pd
display(pd.read_csv(root/'summary.csv'))
display(Image(filename=str(root/'learning.png')))
""")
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
(out / "hide.ipynb").write_text(json.dumps(nb, indent=1))
meta = json.loads(Path("notebooks-tank/kernel-metadata.json").read_text())
meta.update(
    id="h0neyp0t/agon-hider" if hiding else "h0neyp0t/agon-hide-and-seek",
    title="AGON Hider" if hiding else "AGON Hide and Seek",
    code_file="hide.ipynb",
    is_private=True,
)
(out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
