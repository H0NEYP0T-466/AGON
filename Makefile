PY = .venv/bin/python
PORT ?= 8126
.PHONY: install build start test browser demo notebook kaggle fetch import
install:
	test -x $(PY) || uv venv --python 3.12 .venv
	uv pip install --python $(PY) -r requirements.lock --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cpu
	cd frontend && npm ci
	$(MAKE) archives
.PHONY: archives
archives:
	$(PY) -m scripts.archives
build:
	cd frontend && npm run build
start:
	$(PY) -m uvicorn backend.app:app --host 127.0.0.1 --port $(PORT)
test:
	$(PY) -m pytest -q
	cd frontend && npx tsc --noEmit
browser:
	AGON_URL=http://127.0.0.1:$(PORT) $(PY) scripts/browser.py
demo:
	$(PY) -u -m agon.experiment --root runs/demo --steps 100000 --n 20 --resume
notebook:
	$(PY) scripts/notebook.py
kaggle: notebook
	kaggle kernels push -p notebooks
fetch:
	bash scripts/fetch-kaggle.sh
import:
	$(PY) -m scripts.import_run runs/download/AGON-Velocity.zip
.PHONY: record
record:
	AGON_URL=http://127.0.0.1:$(PORT) $(PY) scripts/record.py

.PHONY: tank-demo tank-notebook tank-kaggle tank-fetch tank-import tank-browser tank-record tank-report
tank-demo:
	$(PY) -u -c 'from tank.report import experiment; experiment("runs/tank-demo",100000,469,"cpu",resume=True,n=20)'
tank-notebook:
	$(PY) -m scripts.tank_notebook
tank-kaggle: tank-notebook
	kaggle kernels push -p notebooks-tank
tank-fetch:
	bash scripts/fetch-tank.sh
tank-import:
	$(PY) -m scripts.import_tank runs/tank-download/AGON-Tank.zip
tank-browser:
	AGON_URL=http://127.0.0.1:$(PORT) $(PY) scripts/tank_browser.py
tank-record:
	AGON_URL=http://127.0.0.1:$(PORT) $(PY) scripts/record.py --tank
tank-report:
	$(PY) -m scripts.tank_results
	$(PY) -m scripts.tank_motion

.PHONY: survival-notebook survival-kaggle survival-fetch survival-import survival-report survival-record
survival-notebook:
	$(PY) -m scripts.survival_notebook
survival-kaggle: survival-notebook
	kaggle kernels push -p notebooks-survival
survival-fetch:
	kaggle kernels output h0neyp0t/agon-tank-survival -p runs/survival-download --page-size 200 --file-pattern '^AGON-Survival[.]zip$$'
survival-import:
	$(PY) -m scripts.import_survival
survival-report:
	$(PY) -m scripts.survival_results
survival-record:
	AGON_URL=http://127.0.0.1:$(PORT) $(PY) scripts/record.py --survival

.PHONY: hide-demo hide-notebook hide-kaggle hide-fetch hide-import hide-report hide-browser hide-record
hide-demo: SHELL := /bin/bash
hide-demo:
	set -o pipefail && $(PY) -u -c 'from hide.report import experiment; experiment("runs/hide-demo",steps=100000,n=20,seed=472,resume=True)' | tee runs/hide-demo.log
hide-notebook:
	$(PY) -m scripts.hide_notebook
hide-kaggle: hide-notebook
	kaggle kernels push -p notebooks-hide
hide-fetch:
	kaggle kernels output h0neyp0t/agon-hide-and-seek -p runs/hide-download --page-size 300 --file-pattern '^AGON-Hide[.]zip$$'
hide-import:
	$(PY) -m scripts.import_hide
hide-report:
	$(PY) -m scripts.hide_results
	$(PY) -m scripts.hide_chases
hide-browser:
	AGON_URL=http://127.0.0.1:$(PORT) $(PY) scripts/hide_browser.py
hide-record:
	HIDE_VIDEO=1 AGON_URL=http://127.0.0.1:$(PORT) $(PY) scripts/hide_browser.py

.PHONY: flee-demo flee-notebook flee-kaggle flee-fetch flee-import flee-report flee-browser flee-record
flee-demo: SHELL := /bin/bash
flee-demo:
	mkdir -p runs
	set -o pipefail && $(PY) -u -c 'from hide.report import experiment; experiment("runs/flee-demo",steps=100000,n=20,seed=474,resume=True,hiding=True)' | tee runs/flee-demo.log
flee-notebook:
	$(PY) -m scripts.hide_notebook --hider
flee-kaggle: flee-notebook
	kaggle kernels push -p notebooks-flee
flee-fetch:
	kaggle kernels output h0neyp0t/agon-hider -p runs/flee-download --page-size 300 --file-pattern '^AGON-Flee[.]zip$$'
flee-import:
	$(PY) -m scripts.import_hide --hider
flee-report:
	$(PY) -m scripts.flee_results
flee-browser:
	AGON_URL=http://127.0.0.1:$(PORT) HIDER=1 $(PY) scripts/hide_browser.py
flee-record:
	HIDE_VIDEO=1 AGON_URL=http://127.0.0.1:$(PORT) HIDER=1 $(PY) scripts/hide_browser.py

.PHONY: vault-notebook vault-kaggle vault-fetch vault-import vault-local vault-browser
vault-notebook:
	$(PY) -m scripts.vault_notebook
vault-kaggle: vault-notebook
	kaggle kernels push -p notebooks-vault
vault-fetch:
	kaggle kernels output h0neyp0t/agon-sequence-vault -p runs/vault-download --page-size 200 --file-pattern '^AGON-Vault[.]zip$$'
vault-import:
	$(PY) -m scripts.import_vault
vault-local:
	$(PY) -u -c 'from vault.report import experiment; experiment("runs/vault-local",steps=200000,seed=476,resume=True)'
vault-browser:
	AGON_URL=http://127.0.0.1:$(PORT) $(PY) scripts/vault_browser.py
.PHONY: vault-record
vault-record:
	AGON_URL=http://127.0.0.1:$(PORT) $(PY) scripts/vault_record.py

.PHONY: settings-browser
settings-browser:
	AGON_URL=http://127.0.0.1:$(PORT) $(PY) scripts/settings_browser.py

.PHONY: pages
pages:
	cd frontend && npm run build -- --mode pages --base ./ --outDir dist-pages
	$(PY) -m scripts.pages
