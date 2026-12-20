# 📦 AGON stack and dependencies

[Local setup](GUIDE.md#run-locally) · [Training notebooks](GUIDE.md#training-notebooks) · [Contributor guide](../CONTRIBUTING.md)

Run `make install` from the project root to install the locked Python and npm packages and rebuild the downloadable archives. The saved RNN, LSTM and Transformer checkpoints run on CPU. You can replay all four games without a GPU or Kaggle account.

## 🛠️ Tech stack

### 💻 Languages

[![Python 3.12](https://img.shields.io/static/v1?label=Python&message=3.12&color=356A99&style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![TypeScript 5.9.3](https://img.shields.io/static/v1?label=TypeScript&message=5.9.3&color=3178C6&style=for-the-badge&logo=typescript&logoColor=white)](https://www.typescriptlang.org/)
[![C++ 17](https://img.shields.io/static/v1?label=C%2B%2B&message=17&color=00599C&style=for-the-badge&logo=cplusplus&logoColor=white)](https://isocpp.org/)
[![Bash scripts](https://img.shields.io/static/v1?label=Bash&message=scripts&color=424B55&style=for-the-badge&logo=gnubash&logoColor=white)](https://www.gnu.org/software/bash/)

### 🧠 Frameworks and libraries

[![PyTorch policies](https://img.shields.io/static/v1?label=PyTorch&message=policies&color=C13E27&style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![FastAPI API](https://img.shields.io/static/v1?label=FastAPI&message=API&color=00796B&style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![React controls](https://img.shields.io/static/v1?label=React&message=controls&color=146D86&style=for-the-badge&logo=react&logoColor=white)](https://react.dev/)
[![PixiJS rendering](https://img.shields.io/static/v1?label=PixiJS&message=rendering&color=B61A6E&style=for-the-badge)](https://pixijs.com/)

PyTorch runs the policies. FastAPI serves the game data and replays. React manages the controls, and PixiJS draws the arenas. NumPy and Matplotlib support evaluation and reporting.

### 🗃️ Data storage

[![Local files JSON + CSV](https://img.shields.io/static/v1?label=Local%20files&message=JSON%20%2B%20CSV&color=4B5A6C&style=for-the-badge)](../runs/)
[![Checkpoints .pt](https://img.shields.io/static/v1?label=Checkpoints&message=.pt&color=4B5A6C&style=for-the-badge)](../runs/)

The [runs directory](../runs/) holds the model weights, replay data and evaluation results. No database server is required.

### 🧰 Development, build and test tools

[![Git source](https://img.shields.io/static/v1?label=Git&message=source&color=C23E26&style=for-the-badge&logo=git&logoColor=white)](https://git-scm.com/)
[![uv Python](https://img.shields.io/static/v1?label=uv&message=Python&color=67409A&style=for-the-badge&logo=uv&logoColor=white)](https://docs.astral.sh/uv/)
[![GNU Make tasks](https://img.shields.io/static/v1?label=GNU%20Make&message=tasks&color=235A87&style=for-the-badge)](https://www.gnu.org/software/make/)
[![g++ C++17](https://img.shields.io/static/v1?label=g%2B%2B&message=C%2B%2B17&color=235A87&style=for-the-badge)](https://gcc.gnu.org/)
[![Node.js 22.12+](https://img.shields.io/static/v1?label=Node.js&message=22.12%2B&color=397739&style=for-the-badge&logo=nodedotjs&logoColor=white)](https://nodejs.org/)
[![npm frontend](https://img.shields.io/static/v1?label=npm&message=frontend&color=B52C27&style=for-the-badge&logo=npm&logoColor=white)](https://www.npmjs.com/)
[![Vite build](https://img.shields.io/static/v1?label=Vite&message=build&color=5952BD&style=for-the-badge&logo=vite&logoColor=white)](https://vite.dev/)
[![Chromium browser checks](https://img.shields.io/static/v1?label=Chromium&message=browser%20checks&color=3068A3&style=for-the-badge)](https://www.chromium.org/)
[![FFmpeg libx264](https://img.shields.io/static/v1?label=FFmpeg&message=libx264&color=237632&style=for-the-badge&logo=ffmpeg&logoColor=white)](https://ffmpeg.org/)

The [Makefile](../Makefile) defines the local build and test commands. Tank Arena and Hide & Seek use C++17 simulation code. Browser checks use Playwright with Chromium. Recording a demo also requires FFmpeg with the `libx264` encoder.

### ☁️ Hosting and optional training

[![Uvicorn localhost](https://img.shields.io/static/v1?label=Uvicorn&message=localhost&color=285667&style=for-the-badge)](https://www.uvicorn.org/)
[![Kaggle training](https://img.shields.io/static/v1?label=Kaggle&message=training&color=176787&style=for-the-badge&logo=kaggle&logoColor=white)](https://www.kaggle.com/code)

`make start` serves the built app at [127.0.0.1:8126](http://127.0.0.1:8126). The Kaggle CLI submits notebooks and downloads training results. Notebook environments supply IPython and, for notebooks that use data frames, pandas. These tools have no version pins in the local manifests.

[![kaggle CLI](https://img.shields.io/static/v1?label=kaggle&message=CLI&color=536476&style=for-the-badge)](https://pypi.org/project/kaggle/)
[![ipython notebooks](https://img.shields.io/static/v1?label=ipython&message=notebooks&color=536476&style=for-the-badge)](https://pypi.org/project/ipython/)
[![pandas notebooks](https://img.shields.io/static/v1?label=pandas&message=notebooks&color=536476&style=for-the-badge)](https://pypi.org/project/pandas/)

## 📋 Dependencies and packages

The badges below show the versions recorded in the lockfiles. Select a badge to open its package registry. When a lockfile changes, update the corresponding badges and counts.

| Ecosystem | Direct runtime | Direct development | Other required | Platform-specific | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Python](../pyproject.toml) · [lockfile](../requirements.lock) | 6 | 4 | 36 | 0 | 46 |
| [npm](../frontend/package.json) · [lockfile](../frontend/package-lock.json) | 6 | 5 | 23 | 53 | 87 |

### 🟢 Runtime dependencies

**Python** · The local install uses the CPU build of PyTorch.

[![fastapi 0.168.3](https://img.shields.io/static/v1?label=fastapi&message=0.168.3&color=07685D&style=for-the-badge)](https://pypi.org/project/fastapi/)
[![matplotlib 3.11.2](https://img.shields.io/static/v1?label=matplotlib&message=3.11.2&color=07685D&style=for-the-badge)](https://pypi.org/project/matplotlib/)
[![numpy 2.5.5](https://img.shields.io/static/v1?label=numpy&message=2.5.5&color=07685D&style=for-the-badge)](https://pypi.org/project/numpy/)
[![torch 2.14.1+cpu](https://img.shields.io/static/v1?label=torch&message=2.14.1%2Bcpu&color=07685D&style=for-the-badge)](https://download.pytorch.org/whl/cpu/torch/)
[![uvicorn 0.58.0](https://img.shields.io/static/v1?label=uvicorn&message=0.58.0&color=07685D&style=for-the-badge)](https://pypi.org/project/uvicorn/)
[![websockets 17.1](https://img.shields.io/static/v1?label=websockets&message=17.1&color=07685D&style=for-the-badge)](https://pypi.org/project/websockets/)

**Frontend** · The app bundles Inter and Barlow Condensed with its icons and rendering libraries.

[![@fontsource-variable/inter 5.3.2](https://img.shields.io/static/v1?label=%40fontsource-variable%2Finter&message=5.3.2&color=07685D&style=for-the-badge)](https://www.npmjs.com/package/@fontsource-variable/inter)
[![@fontsource/barlow-condensed 5.3.1](https://img.shields.io/static/v1?label=%40fontsource%2Fbarlow-condensed&message=5.3.1&color=07685D&style=for-the-badge)](https://www.npmjs.com/package/@fontsource/barlow-condensed)
[![lucide-react 1.94.0](https://img.shields.io/static/v1?label=lucide-react&message=1.94.0&color=07685D&style=for-the-badge)](https://www.npmjs.com/package/lucide-react)
[![pixi.js 8.23.0](https://img.shields.io/static/v1?label=pixi.js&message=8.23.0&color=07685D&style=for-the-badge)](https://www.npmjs.com/package/pixi.js)
[![react 19.2.7](https://img.shields.io/static/v1?label=react&message=19.2.7&color=07685D&style=for-the-badge)](https://www.npmjs.com/package/react)
[![react-dom 19.2.7](https://img.shields.io/static/v1?label=react-dom&message=19.2.7&color=07685D&style=for-the-badge)](https://www.npmjs.com/package/react-dom)

### 🧪 Development, build and test dependencies

**Python** · pytest and HTTPX cover application behavior. Playwright drives the browser checks and Ruff checks Python style.

[![httpx 0.29.0](https://img.shields.io/static/v1?label=httpx&message=0.29.0&color=5551A1&style=for-the-badge)](https://pypi.org/project/httpx/)
[![playwright 1.64.1](https://img.shields.io/static/v1?label=playwright&message=1.64.1&color=5551A1&style=for-the-badge)](https://pypi.org/project/playwright/)
[![pytest 9.2.0](https://img.shields.io/static/v1?label=pytest&message=9.2.0&color=5551A1&style=for-the-badge)](https://pypi.org/project/pytest/)
[![ruff 0.17.8](https://img.shields.io/static/v1?label=ruff&message=0.17.8&color=5551A1&style=for-the-badge)](https://pypi.org/project/ruff/)

**Frontend** · TypeScript checks types, Vite builds the app and Prettier formats the source.

[![@types/react 19.2.18](https://img.shields.io/static/v1?label=%40types%2Freact&message=19.2.18&color=5551A1&style=for-the-badge)](https://www.npmjs.com/package/@types/react)
[![@types/react-dom 19.2.7](https://img.shields.io/static/v1?label=%40types%2Freact-dom&message=19.2.7&color=5551A1&style=for-the-badge)](https://www.npmjs.com/package/@types/react-dom)
[![prettier 3.10.3](https://img.shields.io/static/v1?label=prettier&message=3.10.3&color=5551A1&style=for-the-badge)](https://www.npmjs.com/package/prettier)
[![typescript 5.9.3](https://img.shields.io/static/v1?label=typescript&message=5.9.3&color=5551A1&style=for-the-badge)](https://www.npmjs.com/package/typescript)
[![vite 7.3.8](https://img.shields.io/static/v1?label=vite&message=7.3.8&color=5551A1&style=for-the-badge)](https://www.npmjs.com/package/vite)

### 🔗 Transitive dependencies

These packages enter through the direct dependencies. For example, FastAPI brings in Pydantic, which AGON uses to validate requests.

<details>
<summary>Python · application and development (36)</summary>

[![annotated-doc 0.0.7](https://img.shields.io/static/v1?label=annotated-doc&message=0.0.7&color=235A87&style=for-the-badge)](https://pypi.org/project/annotated-doc/)
[![annotated-types 0.8.0](https://img.shields.io/static/v1?label=annotated-types&message=0.8.0&color=235A87&style=for-the-badge)](https://pypi.org/project/annotated-types/)
[![anyio 4.16.0](https://img.shields.io/static/v1?label=anyio&message=4.16.0&color=235A87&style=for-the-badge)](https://pypi.org/project/anyio/)
[![certifi 2026.11.20](https://img.shields.io/static/v1?label=certifi&message=2026.11.20&color=235A87&style=for-the-badge)](https://pypi.org/project/certifi/)
[![click 8.5.1](https://img.shields.io/static/v1?label=click&message=8.5.1&color=235A87&style=for-the-badge)](https://pypi.org/project/click/)
[![contourpy 1.4.0](https://img.shields.io/static/v1?label=contourpy&message=1.4.0&color=235A87&style=for-the-badge)](https://pypi.org/project/contourpy/)
[![cycler 0.12.1](https://img.shields.io/static/v1?label=cycler&message=0.12.1&color=235A87&style=for-the-badge)](https://pypi.org/project/cycler/)
[![filelock 4.6.2](https://img.shields.io/static/v1?label=filelock&message=4.6.2&color=235A87&style=for-the-badge)](https://pypi.org/project/filelock/)
[![fonttools 4.69.1](https://img.shields.io/static/v1?label=fonttools&message=4.69.1&color=235A87&style=for-the-badge)](https://pypi.org/project/fonttools/)
[![fsspec 2026.9.0](https://img.shields.io/static/v1?label=fsspec&message=2026.9.0&color=235A87&style=for-the-badge)](https://pypi.org/project/fsspec/)
[![greenlet 3.5.6](https://img.shields.io/static/v1?label=greenlet&message=3.5.6&color=235A87&style=for-the-badge)](https://pypi.org/project/greenlet/)
[![h11 0.16.0](https://img.shields.io/static/v1?label=h11&message=0.16.0&color=235A87&style=for-the-badge)](https://pypi.org/project/h11/)
[![httpcore 1.0.9](https://img.shields.io/static/v1?label=httpcore&message=1.0.9&color=235A87&style=for-the-badge)](https://pypi.org/project/httpcore/)
[![idna 3.22](https://img.shields.io/static/v1?label=idna&message=3.22&color=235A87&style=for-the-badge)](https://pypi.org/project/idna/)
[![iniconfig 2.3.1](https://img.shields.io/static/v1?label=iniconfig&message=2.3.1&color=235A87&style=for-the-badge)](https://pypi.org/project/iniconfig/)
[![jinja2 3.1.6](https://img.shields.io/static/v1?label=jinja2&message=3.1.6&color=235A87&style=for-the-badge)](https://pypi.org/project/jinja2/)
[![kiwisolver 1.5.1](https://img.shields.io/static/v1?label=kiwisolver&message=1.5.1&color=235A87&style=for-the-badge)](https://pypi.org/project/kiwisolver/)
[![markupsafe 3.0.4](https://img.shields.io/static/v1?label=markupsafe&message=3.0.4&color=235A87&style=for-the-badge)](https://pypi.org/project/markupsafe/)
[![mpmath 1.3.0](https://img.shields.io/static/v1?label=mpmath&message=1.3.0&color=235A87&style=for-the-badge)](https://pypi.org/project/mpmath/)
[![networkx 3.7](https://img.shields.io/static/v1?label=networkx&message=3.7&color=235A87&style=for-the-badge)](https://pypi.org/project/networkx/)
[![opentelemetry-api 1.46.2](https://img.shields.io/static/v1?label=opentelemetry-api&message=1.46.2&color=235A87&style=for-the-badge)](https://pypi.org/project/opentelemetry-api/)
[![packaging 26.4](https://img.shields.io/static/v1?label=packaging&message=26.4&color=235A87&style=for-the-badge)](https://pypi.org/project/packaging/)
[![pillow 13.0.0](https://img.shields.io/static/v1?label=pillow&message=13.0.0&color=235A87&style=for-the-badge)](https://pypi.org/project/pillow/)
[![pluggy 1.7.0](https://img.shields.io/static/v1?label=pluggy&message=1.7.0&color=235A87&style=for-the-badge)](https://pypi.org/project/pluggy/)
[![pydantic 2.14.4](https://img.shields.io/static/v1?label=pydantic&message=2.14.4&color=235A87&style=for-the-badge)](https://pypi.org/project/pydantic/)
[![pydantic-core 2.50.5](https://img.shields.io/static/v1?label=pydantic-core&message=2.50.5&color=235A87&style=for-the-badge)](https://pypi.org/project/pydantic-core/)
[![pyee 13.0.1](https://img.shields.io/static/v1?label=pyee&message=13.0.1&color=235A87&style=for-the-badge)](https://pypi.org/project/pyee/)
[![pygments 2.21.0](https://img.shields.io/static/v1?label=pygments&message=2.21.0&color=235A87&style=for-the-badge)](https://pypi.org/project/pygments/)
[![pyparsing 3.3.3](https://img.shields.io/static/v1?label=pyparsing&message=3.3.3&color=235A87&style=for-the-badge)](https://pypi.org/project/pyparsing/)
[![python-dateutil 4.0.0](https://img.shields.io/static/v1?label=python-dateutil&message=4.0.0&color=235A87&style=for-the-badge)](https://pypi.org/project/python-dateutil/)
[![setuptools 84.2.1](https://img.shields.io/static/v1?label=setuptools&message=84.2.1&color=235A87&style=for-the-badge)](https://pypi.org/project/setuptools/)
[![starlette 1.11.0](https://img.shields.io/static/v1?label=starlette&message=1.11.0&color=235A87&style=for-the-badge)](https://pypi.org/project/starlette/)
[![sympy 1.14.0](https://img.shields.io/static/v1?label=sympy&message=1.14.0&color=235A87&style=for-the-badge)](https://pypi.org/project/sympy/)
[![typing-extensions 4.16.0](https://img.shields.io/static/v1?label=typing-extensions&message=4.16.0&color=235A87&style=for-the-badge)](https://pypi.org/project/typing-extensions/)
[![typing-inspection 0.4.5](https://img.shields.io/static/v1?label=typing-inspection&message=0.4.5&color=235A87&style=for-the-badge)](https://pypi.org/project/typing-inspection/)
[![tzdata 2026.6](https://img.shields.io/static/v1?label=tzdata&message=2026.6&color=235A87&style=for-the-badge)](https://pypi.org/project/tzdata/)

</details>

<details>
<summary>npm · runtime (12)</summary>

[![@types/earcut 3.0.0](https://img.shields.io/static/v1?label=%40types%2Fearcut&message=3.0.0&color=07685D&style=for-the-badge)](https://www.npmjs.com/package/@types/earcut)
[![@webgpu/types 0.1.74](https://img.shields.io/static/v1?label=%40webgpu%2Ftypes&message=0.1.74&color=07685D&style=for-the-badge)](https://www.npmjs.com/package/@webgpu/types)
[![@xmldom/xmldom 0.8.15](https://img.shields.io/static/v1?label=%40xmldom%2Fxmldom&message=0.8.15&color=07685D&style=for-the-badge)](https://www.npmjs.com/package/@xmldom/xmldom)
[![colord 2.14.1](https://img.shields.io/static/v1?label=colord&message=2.14.1&color=07685D&style=for-the-badge)](https://www.npmjs.com/package/colord)
[![earcut 3.2.5](https://img.shields.io/static/v1?label=earcut&message=3.2.5&color=07685D&style=for-the-badge)](https://www.npmjs.com/package/earcut)
[![eventemitter3 5.0.4](https://img.shields.io/static/v1?label=eventemitter3&message=5.0.4&color=07685D&style=for-the-badge)](https://www.npmjs.com/package/eventemitter3)
[![gifuct-js 2.1.2](https://img.shields.io/static/v1?label=gifuct-js&message=2.1.2&color=07685D&style=for-the-badge)](https://www.npmjs.com/package/gifuct-js)
[![ismobilejs 1.1.1](https://img.shields.io/static/v1?label=ismobilejs&message=1.1.1&color=07685D&style=for-the-badge)](https://www.npmjs.com/package/ismobilejs)
[![js-binary-schema-parser 2.0.3](https://img.shields.io/static/v1?label=js-binary-schema-parser&message=2.0.3&color=07685D&style=for-the-badge)](https://www.npmjs.com/package/js-binary-schema-parser)
[![parse-svg-path 0.2.0](https://img.shields.io/static/v1?label=parse-svg-path&message=0.2.0&color=07685D&style=for-the-badge)](https://www.npmjs.com/package/parse-svg-path)
[![scheduler 0.27.0](https://img.shields.io/static/v1?label=scheduler&message=0.27.0&color=07685D&style=for-the-badge)](https://www.npmjs.com/package/scheduler)
[![tiny-lru 11.4.7](https://img.shields.io/static/v1?label=tiny-lru&message=11.4.7&color=07685D&style=for-the-badge)](https://www.npmjs.com/package/tiny-lru)

</details>

<details>
<summary>npm · development and build (11)</summary>

[![@types/estree 1.0.11](https://img.shields.io/static/v1?label=%40types%2Festree&message=1.0.11&color=5551A1&style=for-the-badge)](https://www.npmjs.com/package/@types/estree)
[![csstype 3.2.4](https://img.shields.io/static/v1?label=csstype&message=3.2.4&color=5551A1&style=for-the-badge)](https://www.npmjs.com/package/csstype)
[![esbuild 0.28.2](https://img.shields.io/static/v1?label=esbuild&message=0.28.2&color=5551A1&style=for-the-badge)](https://www.npmjs.com/package/esbuild)
[![fdir 6.5.0](https://img.shields.io/static/v1?label=fdir&message=6.5.0&color=5551A1&style=for-the-badge)](https://www.npmjs.com/package/fdir)
[![nanoid 3.3.20](https://img.shields.io/static/v1?label=nanoid&message=3.3.20&color=5551A1&style=for-the-badge)](https://www.npmjs.com/package/nanoid)
[![picocolors 1.1.1](https://img.shields.io/static/v1?label=picocolors&message=1.1.1&color=5551A1&style=for-the-badge)](https://www.npmjs.com/package/picocolors)
[![picomatch 4.0.7](https://img.shields.io/static/v1?label=picomatch&message=4.0.7&color=5551A1&style=for-the-badge)](https://www.npmjs.com/package/picomatch)
[![postcss 8.5.35](https://img.shields.io/static/v1?label=postcss&message=8.5.35&color=5551A1&style=for-the-badge)](https://www.npmjs.com/package/postcss)
[![rollup 4.71.1](https://img.shields.io/static/v1?label=rollup&message=4.71.1&color=5551A1&style=for-the-badge)](https://www.npmjs.com/package/rollup)
[![source-map-js 1.3.0](https://img.shields.io/static/v1?label=source-map-js&message=1.3.0&color=5551A1&style=for-the-badge)](https://www.npmjs.com/package/source-map-js)
[![tinyglobby 0.2.17](https://img.shields.io/static/v1?label=tinyglobby&message=0.2.17&color=5551A1&style=for-the-badge)](https://www.npmjs.com/package/tinyglobby)

</details>

### 🧩 Peer and optional dependencies

The frontend declares no direct peer or optional dependencies. Its lockfile includes optional native packages for several operating systems and CPU architectures. npm selects the ones that match the installation platform.

<details>
<summary>esbuild binaries (26)</summary>

[![@esbuild/aix-ppc64 0.28.2](https://img.shields.io/static/v1?label=%40esbuild%2Faix-ppc64&message=0.28.2&color=536476&style=for-the-badge)](https://www.npmjs.com/package/@esbuild/aix-ppc64)
[![@esbuild/android-arm 0.28.2](https://img.shields.io/static/v1?label=%40esbuild%2Fandroid-arm&message=0.28.2&color=536476&style=for-the-badge)](https://www.npmjs.com/package/@esbuild/android-arm)
[![@esbuild/android-arm64 0.28.2](https://img.shields.io/static/v1?label=%40esbuild%2Fandroid-arm64&message=0.28.2&color=536476&style=for-the-badge)](https://www.npmjs.com/package/@esbuild/android-arm64)
[![@esbuild/android-x64 0.28.2](https://img.shields.io/static/v1?label=%40esbuild%2Fandroid-x64&message=0.28.2&color=536476&style=for-the-badge)](https://www.npmjs.com/package/@esbuild/android-x64)
[![@esbuild/darwin-arm64 0.28.2](https://img.shields.io/static/v1?label=%40esbuild%2Fdarwin-arm64&message=0.28.2&color=536476&style=for-the-badge)](https://www.npmjs.com/package/@esbuild/darwin-arm64)
[![@esbuild/darwin-x64 0.28.2](https://img.shields.io/static/v1?label=%40esbuild%2Fdarwin-x64&message=0.28.2&color=536476&style=for-the-badge)](https://www.npmjs.com/package/@esbuild/darwin-x64)
[![@esbuild/freebsd-arm64 0.28.2](https://img.shields.io/static/v1?label=%40esbuild%2Ffreebsd-arm64&message=0.28.2&color=536476&style=for-the-badge)](https://www.npmjs.com/package/@esbuild/freebsd-arm64)
[![@esbuild/freebsd-x64 0.28.2](https://img.shields.io/static/v1?label=%40esbuild%2Ffreebsd-x64&message=0.28.2&color=536476&style=for-the-badge)](https://www.npmjs.com/package/@esbuild/freebsd-x64)
[![@esbuild/linux-arm 0.28.2](https://img.shields.io/static/v1?label=%40esbuild%2Flinux-arm&message=0.28.2&color=536476&style=for-the-badge)](https://www.npmjs.com/package/@esbuild/linux-arm)
[![@esbuild/linux-arm64 0.28.2](https://img.shields.io/static/v1?label=%40esbuild%2Flinux-arm64&message=0.28.2&color=536476&style=for-the-badge)](https://www.npmjs.com/package/@esbuild/linux-arm64)
[![@esbuild/linux-ia32 0.28.2](https://img.shields.io/static/v1?label=%40esbuild%2Flinux-ia32&message=0.28.2&color=536476&style=for-the-badge)](https://www.npmjs.com/package/@esbuild/linux-ia32)
[![@esbuild/linux-loong64 0.28.2](https://img.shields.io/static/v1?label=%40esbuild%2Flinux-loong64&message=0.28.2&color=536476&style=for-the-badge)](https://www.npmjs.com/package/@esbuild/linux-loong64)
[![@esbuild/linux-mips64el 0.28.2](https://img.shields.io/static/v1?label=%40esbuild%2Flinux-mips64el&message=0.28.2&color=536476&style=for-the-badge)](https://www.npmjs.com/package/@esbuild/linux-mips64el)
[![@esbuild/linux-ppc64 0.28.2](https://img.shields.io/static/v1?label=%40esbuild%2Flinux-ppc64&message=0.28.2&color=536476&style=for-the-badge)](https://www.npmjs.com/package/@esbuild/linux-ppc64)
[![@esbuild/linux-riscv64 0.28.2](https://img.shields.io/static/v1?label=%40esbuild%2Flinux-riscv64&message=0.28.2&color=536476&style=for-the-badge)](https://www.npmjs.com/package/@esbuild/linux-riscv64)
[![@esbuild/linux-s390x 0.28.2](https://img.shields.io/static/v1?label=%40esbuild%2Flinux-s390x&message=0.28.2&color=536476&style=for-the-badge)](https://www.npmjs.com/package/@esbuild/linux-s390x)
[![@esbuild/linux-x64 0.28.2](https://img.shields.io/static/v1?label=%40esbuild%2Flinux-x64&message=0.28.2&color=536476&style=for-the-badge)](https://www.npmjs.com/package/@esbuild/linux-x64)
[![@esbuild/netbsd-arm64 0.28.2](https://img.shields.io/static/v1?label=%40esbuild%2Fnetbsd-arm64&message=0.28.2&color=536476&style=for-the-badge)](https://www.npmjs.com/package/@esbuild/netbsd-arm64)
[![@esbuild/netbsd-x64 0.28.2](https://img.shields.io/static/v1?label=%40esbuild%2Fnetbsd-x64&message=0.28.2&color=536476&style=for-the-badge)](https://www.npmjs.com/package/@esbuild/netbsd-x64)
[![@esbuild/openbsd-arm64 0.28.2](https://img.shields.io/static/v1?label=%40esbuild%2Fopenbsd-arm64&message=0.28.2&color=536476&style=for-the-badge)](https://www.npmjs.com/package/@esbuild/openbsd-arm64)
[![@esbuild/openbsd-x64 0.28.2](https://img.shields.io/static/v1?label=%40esbuild%2Fopenbsd-x64&message=0.28.2&color=536476&style=for-the-badge)](https://www.npmjs.com/package/@esbuild/openbsd-x64)
[![@esbuild/openharmony-arm64 0.28.2](https://img.shields.io/static/v1?label=%40esbuild%2Fopenharmony-arm64&message=0.28.2&color=536476&style=for-the-badge)](https://www.npmjs.com/package/@esbuild/openharmony-arm64)
[![@esbuild/sunos-x64 0.28.2](https://img.shields.io/static/v1?label=%40esbuild%2Fsunos-x64&message=0.28.2&color=536476&style=for-the-badge)](https://www.npmjs.com/package/@esbuild/sunos-x64)
[![@esbuild/win32-arm64 0.28.2](https://img.shields.io/static/v1?label=%40esbuild%2Fwin32-arm64&message=0.28.2&color=536476&style=for-the-badge)](https://www.npmjs.com/package/@esbuild/win32-arm64)
[![@esbuild/win32-ia32 0.28.2](https://img.shields.io/static/v1?label=%40esbuild%2Fwin32-ia32&message=0.28.2&color=536476&style=for-the-badge)](https://www.npmjs.com/package/@esbuild/win32-ia32)
[![@esbuild/win32-x64 0.28.2](https://img.shields.io/static/v1?label=%40esbuild%2Fwin32-x64&message=0.28.2&color=536476&style=for-the-badge)](https://www.npmjs.com/package/@esbuild/win32-x64)

</details>

<details>
<summary>Rollup binaries (26)</summary>

[![@rollup/rollup-android-arm-eabi 4.71.1](https://img.shields.io/static/v1?label=%40rollup%2Frollup-android-arm-eabi&message=4.71.1&color=536476&style=for-the-badge)](https://www.npmjs.com/package/@rollup/rollup-android-arm-eabi)
[![@rollup/rollup-android-arm64 4.71.1](https://img.shields.io/static/v1?label=%40rollup%2Frollup-android-arm64&message=4.71.1&color=536476&style=for-the-badge)](https://www.npmjs.com/package/@rollup/rollup-android-arm64)
[![@rollup/rollup-android-x64 4.71.1](https://img.shields.io/static/v1?label=%40rollup%2Frollup-android-x64&message=4.71.1&color=536476&style=for-the-badge)](https://www.npmjs.com/package/@rollup/rollup-android-x64)
[![@rollup/rollup-darwin-arm64 4.71.1](https://img.shields.io/static/v1?label=%40rollup%2Frollup-darwin-arm64&message=4.71.1&color=536476&style=for-the-badge)](https://www.npmjs.com/package/@rollup/rollup-darwin-arm64)
[![@rollup/rollup-darwin-x64 4.71.1](https://img.shields.io/static/v1?label=%40rollup%2Frollup-darwin-x64&message=4.71.1&color=536476&style=for-the-badge)](https://www.npmjs.com/package/@rollup/rollup-darwin-x64)
[![@rollup/rollup-freebsd-arm64 4.71.1](https://img.shields.io/static/v1?label=%40rollup%2Frollup-freebsd-arm64&message=4.71.1&color=536476&style=for-the-badge)](https://www.npmjs.com/package/@rollup/rollup-freebsd-arm64)
[![@rollup/rollup-freebsd-x64 4.71.1](https://img.shields.io/static/v1?label=%40rollup%2Frollup-freebsd-x64&message=4.71.1&color=536476&style=for-the-badge)](https://www.npmjs.com/package/@rollup/rollup-freebsd-x64)
[![@rollup/rollup-linux-arm-gnueabihf 4.71.1](https://img.shields.io/static/v1?label=%40rollup%2Frollup-linux-arm-gnueabihf&message=4.71.1&color=536476&style=for-the-badge)](https://www.npmjs.com/package/@rollup/rollup-linux-arm-gnueabihf)
[![@rollup/rollup-linux-arm-musleabihf 4.71.1](https://img.shields.io/static/v1?label=%40rollup%2Frollup-linux-arm-musleabihf&message=4.71.1&color=536476&style=for-the-badge)](https://www.npmjs.com/package/@rollup/rollup-linux-arm-musleabihf)
[![@rollup/rollup-linux-arm64-gnu 4.71.1](https://img.shields.io/static/v1?label=%40rollup%2Frollup-linux-arm64-gnu&message=4.71.1&color=536476&style=for-the-badge)](https://www.npmjs.com/package/@rollup/rollup-linux-arm64-gnu)
[![@rollup/rollup-linux-arm64-musl 4.71.1](https://img.shields.io/static/v1?label=%40rollup%2Frollup-linux-arm64-musl&message=4.71.1&color=536476&style=for-the-badge)](https://www.npmjs.com/package/@rollup/rollup-linux-arm64-musl)
[![@rollup/rollup-linux-loong64-gnu 4.71.1](https://img.shields.io/static/v1?label=%40rollup%2Frollup-linux-loong64-gnu&message=4.71.1&color=536476&style=for-the-badge)](https://www.npmjs.com/package/@rollup/rollup-linux-loong64-gnu)
[![@rollup/rollup-linux-loong64-musl 4.71.1](https://img.shields.io/static/v1?label=%40rollup%2Frollup-linux-loong64-musl&message=4.71.1&color=536476&style=for-the-badge)](https://www.npmjs.com/package/@rollup/rollup-linux-loong64-musl)
[![@rollup/rollup-linux-ppc64-gnu 4.71.1](https://img.shields.io/static/v1?label=%40rollup%2Frollup-linux-ppc64-gnu&message=4.71.1&color=536476&style=for-the-badge)](https://www.npmjs.com/package/@rollup/rollup-linux-ppc64-gnu)
[![@rollup/rollup-linux-ppc64-musl 4.71.1](https://img.shields.io/static/v1?label=%40rollup%2Frollup-linux-ppc64-musl&message=4.71.1&color=536476&style=for-the-badge)](https://www.npmjs.com/package/@rollup/rollup-linux-ppc64-musl)
[![@rollup/rollup-linux-riscv64-gnu 4.71.1](https://img.shields.io/static/v1?label=%40rollup%2Frollup-linux-riscv64-gnu&message=4.71.1&color=536476&style=for-the-badge)](https://www.npmjs.com/package/@rollup/rollup-linux-riscv64-gnu)
[![@rollup/rollup-linux-riscv64-musl 4.71.1](https://img.shields.io/static/v1?label=%40rollup%2Frollup-linux-riscv64-musl&message=4.71.1&color=536476&style=for-the-badge)](https://www.npmjs.com/package/@rollup/rollup-linux-riscv64-musl)
[![@rollup/rollup-linux-s390x-gnu 4.71.1](https://img.shields.io/static/v1?label=%40rollup%2Frollup-linux-s390x-gnu&message=4.71.1&color=536476&style=for-the-badge)](https://www.npmjs.com/package/@rollup/rollup-linux-s390x-gnu)
[![@rollup/rollup-linux-x64-gnu 4.71.1](https://img.shields.io/static/v1?label=%40rollup%2Frollup-linux-x64-gnu&message=4.71.1&color=536476&style=for-the-badge)](https://www.npmjs.com/package/@rollup/rollup-linux-x64-gnu)
[![@rollup/rollup-linux-x64-musl 4.71.1](https://img.shields.io/static/v1?label=%40rollup%2Frollup-linux-x64-musl&message=4.71.1&color=536476&style=for-the-badge)](https://www.npmjs.com/package/@rollup/rollup-linux-x64-musl)
[![@rollup/rollup-openbsd-x64 4.71.1](https://img.shields.io/static/v1?label=%40rollup%2Frollup-openbsd-x64&message=4.71.1&color=536476&style=for-the-badge)](https://www.npmjs.com/package/@rollup/rollup-openbsd-x64)
[![@rollup/rollup-openharmony-arm64 4.71.1](https://img.shields.io/static/v1?label=%40rollup%2Frollup-openharmony-arm64&message=4.71.1&color=536476&style=for-the-badge)](https://www.npmjs.com/package/@rollup/rollup-openharmony-arm64)
[![@rollup/rollup-win32-arm64-msvc 4.71.1](https://img.shields.io/static/v1?label=%40rollup%2Frollup-win32-arm64-msvc&message=4.71.1&color=536476&style=for-the-badge)](https://www.npmjs.com/package/@rollup/rollup-win32-arm64-msvc)
[![@rollup/rollup-win32-ia32-msvc 4.71.1](https://img.shields.io/static/v1?label=%40rollup%2Frollup-win32-ia32-msvc&message=4.71.1&color=536476&style=for-the-badge)](https://www.npmjs.com/package/@rollup/rollup-win32-ia32-msvc)
[![@rollup/rollup-win32-x64-gnu 4.71.1](https://img.shields.io/static/v1?label=%40rollup%2Frollup-win32-x64-gnu&message=4.71.1&color=536476&style=for-the-badge)](https://www.npmjs.com/package/@rollup/rollup-win32-x64-gnu)
[![@rollup/rollup-win32-x64-msvc 4.71.1](https://img.shields.io/static/v1?label=%40rollup%2Frollup-win32-x64-msvc&message=4.71.1&color=536476&style=for-the-badge)](https://www.npmjs.com/package/@rollup/rollup-win32-x64-msvc)

</details>

<details>
<summary>macOS file watching (1)</summary>

[![fsevents 2.3.3](https://img.shields.io/static/v1?label=fsevents&message=2.3.3&color=536476&style=for-the-badge)](https://www.npmjs.com/package/fsevents)

</details>
