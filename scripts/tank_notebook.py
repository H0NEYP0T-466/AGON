"""Build a private, self-contained Kaggle notebook from the project files."""

import json
from pathlib import Path

from tank.report import SOURCES

out = Path("notebooks-tank")
out.mkdir(exist_ok=True)
cells = []


def cell(text, kind="code"):
    obj = dict(cell_type=kind, metadata={}, source=text.splitlines(True))
    if kind == "code":
        if not text.startswith("%%"):
            compile(text, "notebook", "exec")
        obj.update(execution_count=None, outputs=[])
    cells.append(obj)


cell(
    """# AGON / Tank Arena
Train four independent PPO agents to dodge and return fire against a moving rival (75% Battle, 25% Survival). A separate sequence predictor estimates a moving target’s displacement. PPO controls approaching, dodging and firing. The turret follows the estimated intercept. Run all cells offline. Evaluation includes held-out layouts, side-swapped matches and a history sensitivity check. Requires the Kaggle Python environment with PyTorch and g++.
""",
    "markdown",
)
cell("""import os, sys, shutil, torch
from pathlib import Path
WORK=Path('/kaggle/working')
os.chdir(WORK)
sys.path.insert(0,str(WORK))
for folder in ('agon','tank'): Path(folder).mkdir(exist_ok=True)
ROOT=WORK/'AGON-Tank'
STEPS=4_000_000
SEED=470
N_TEST=100
DEVICE="cuda" if torch.cuda.is_available() else "cpu"
RESUME_FROM=None # optional path to an extracted matching training directory
if RESUME_FROM: shutil.copytree(RESUME_FROM,ROOT,dirs_exist_ok=True)
print(torch.__version__,DEVICE,torch.cuda.get_device_name() if DEVICE=="cuda" else "")
""")
for name in SOURCES:
    cell("%%writefile " + name + "\n" + Path(name).read_text() + "\n")
cell("""from tank.report import experiment
experiment(ROOT,STEPS,SEED,DEVICE,resume=bool(RESUME_FROM),n=N_TEST)
""")
cell("""from IPython.display import Image, display
import pandas as pd
display(pd.read_csv(ROOT/'summary.csv'))
display(pd.read_csv(ROOT/'duels.csv'))
for plot in ('learning','benchmark','history','compute'):
    display(Image(filename=str(ROOT/(plot+'.png')),width=940))
""")
nb = dict(
    nbformat=4,
    nbformat_minor=4,
    cells=cells,
    metadata=dict(
        kernelspec=dict(display_name="Python 3", language="python", name="python3")
    ),
)
(out / "tank.ipynb").write_text(json.dumps(nb, indent=1))
meta = json.loads(Path("notebooks/kernel-metadata.json").read_text())
meta.update(
    id="h0neyp0t/agon-tank-arena",
    title="AGON Tank Arena",
    code_file="tank.ipynb",
    is_private=True,
    enable_gpu=True,
)
(out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
