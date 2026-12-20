"""Generate a private notebook with the same engine used by the replay API."""

import json
from pathlib import Path

from vault.report import SOURCES

out = Path("notebooks-vault")
out.mkdir(exist_ok=True)
cells = []


def cell(text, markdown=False):
    c = {
        "cell_type": "markdown" if markdown else "code",
        "metadata": {},
        "source": text.splitlines(True),
    }
    if not markdown:
        if not text.startswith("%%"):
            compile(text, "vault.ipynb", "exec")
        c.update(execution_count=None, outputs=[])
    cells.append(c)


cell(
    """# AGON / Sequence Vault
Train four policies using clipped PPO. Each gets three million pad decisions from procedurally generated codes. The shared curriculum introduces longer sequences. Final tests pair 100 seeds across five lengths and four delays under normal recall, visible cues and erased memory. The archive includes weights, optimizer state, training logs, replays, source, test data and figures.""",
    True,
)
cell("""import os,sys,torch,shutil
from pathlib import Path
work=Path('/kaggle/working')
os.chdir(work)
sys.path.insert(0,str(work))
Path("vault").mkdir(exist_ok=True)
root=work/"AGON-Vault"
seed,steps,n=475,3000000,100
device="cuda" if torch.cuda.is_available() else "cpu"
resume_from=None
if resume_from:shutil.copytree(resume_from,root,dirs_exist_ok=True)
print(device,torch.__version__)
""")
for name in SOURCES:
    cell("%%writefile " + name + "\n" + Path(name).read_text() + "\n")
cell("""from vault.report import experiment
experiment(root,device,steps,seed,n,resume=bool(resume_from))
from IPython.display import Image, display
import pandas as pd
display(pd.read_csv(root/"compute.csv"))
for name in ("learning","benchmark","delay"):
    display(Image(filename=str(root/f"{name}.png")))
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
(out / "vault.ipynb").write_text(json.dumps(nb, indent=1))
meta = json.loads(Path("notebooks-hide/kernel-metadata.json").read_text())
meta.update(
    id="h0neyp0t/agon-sequence-vault",
    title="AGON Sequence Vault",
    code_file="vault.ipynb",
    is_private=True,
)
(out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
