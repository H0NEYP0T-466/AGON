"""Generate the independent Survival run without replacing the Battle notebook."""

from pathlib import Path
import json
from tank.report import SOURCES

out = Path("notebooks-survival")
out.mkdir(exist_ok=True)
cells = []


def cell(text, markdown=False):
    data = dict(
        cell_type="markdown" if markdown else "code",
        metadata={},
        source=text.splitlines(True),
    )
    if not markdown:
        if not text.startswith("%%"):
            compile(text, "notebook", "exec")
        data.update(execution_count=None, outputs=[])
    cells.append(data)


cell(
    """# AGON / Survival
Train RNN, LSTM, Transformer and single-frame MLP on the same four million generated shell tracks per model. Predict two velocity components from past sightings. A shared controller scores five movement options by projected danger, clearance and distance to open space. Evaluate all models in the original Tank Arena simulator with firing disabled, including a repeated-frame control on Hard. No external datasets or Battle checkpoints required.""",
    True,
)
cell("""import os, sys, torch
from pathlib import Path
work=Path('/kaggle/working')
os.chdir(work)
sys.path.insert(0,str(work))
for name in ('agon','tank'): Path(name).mkdir(exist_ok=True)
""")
for name in (*SOURCES, "tank/survival.py"):
    cell("%%writefile " + name + "\n" + Path(name).read_text() + "\n")
cell("""from tank.survival import experiment
experiment(work/'AGON-Survival','cuda' if torch.cuda.is_available() else 'cpu')
from IPython.display import display, Image
display(Image(filename='AGON-Survival/survival.png'))
""")
nb = dict(
    nbformat=4,
    nbformat_minor=4,
    cells=cells,
    metadata=dict(
        kernelspec=dict(display_name="Python 3", language="python", name="python3")
    ),
)
(out / "survival.ipynb").write_text(json.dumps(nb, indent=1))
meta = json.loads(Path("notebooks-tank/kernel-metadata.json").read_text())
meta.update(
    id="h0neyp0t/agon-tank-survival",
    title="AGON Tank Survival",
    code_file="survival.ipynb",
    is_private=True,
)
(out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
