"""Produce a private CPU alternative with independent processes, one per model."""

import json
from pathlib import Path

base = Path("notebooks")
out = Path("notebooks-cpu")
out.mkdir(exist_ok=True)
meta = json.loads((base / "kernel-metadata.json").read_text())
meta.update(
    id="h0neyp0t/agon-velocity-cpu", title="AGON Velocity CPU", enable_gpu=False
)
nb = json.loads((base / "velocity.ipynb").read_text())
for cell in nb["cells"]:
    text = "".join(cell["source"])
    if text.startswith("from pathlib"):
        text = text.replace("SEED=466", "SEED=467")
    if text.startswith("from agon.experiment"):
        runner = """import subprocess, time
start=time.perf_counter()
cmd='import sys,torch;torch.set_num_threads(1);from agon.train import train;train(sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),"cpu",bool(int(sys.argv[5])))'
workers=[]
for k in MODELS:
    with (ROOT/f'{k}.log').open('a') as stream:
        workers.append(subprocess.Popen([sys.executable,'-u','-c',cmd,str(ROOT),k,str(STEPS),str(SEED),str(int((ROOT/k/'resume.pt').exists()))],stdout=stream,stderr=subprocess.STDOUT,env={**os.environ,'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'}))
while any(p.poll() is None for p in workers):
    time.sleep(10)
    for k in MODELS:
        lines=(ROOT/f'{k}.log').read_text().splitlines()
        if lines: print(lines[-1],flush=True)
for i,p in enumerate(workers):
    if p.returncode: raise RuntimeError((ROOT/f'{MODELS[i]}.log').read_text()[-3000:])
(ROOT/'parallel-training-seconds.txt').write_text(str(time.perf_counter()-start))
"""
        text = text.replace("with (ROOT/", runner + "with (ROOT/").replace(
            "DEVICE,bool(RESUME_FROM)", "DEVICE,True"
        )
    if cell["cell_type"] == "code" and not text.startswith("%%"):
        compile(text, "nb", "exec")
    cell["source"] = text.splitlines(True)
(out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
(out / "velocity.ipynb").write_text(json.dumps(nb, indent=1))
