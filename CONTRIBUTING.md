# 🤝 Contributing to AGON

AGON compares sequence models under the same game conditions. A useful contribution gives reviewers a way to replay the change and see what happened.

AGON uses the [MIT license](LICENSE). Please follow the [Code of Conduct](CODE_OF_CONDUCT.md) and report vulnerabilities privately through the [security policy](SECURITY.md).

## 🐞 Report a bug or propose a feature

Search [existing issues](https://github.com/H0NEYP0T-466/AGON/issues) first.

- [Report a bug](https://github.com/H0NEYP0T-466/AGON/issues/new?template=bug_report.yml). Include the game, mode, seed, difficulty, training run, model and checkpoint. List the steps through **Run**, then identify the first frame where the result differs from what you expected. Include your environment and any relevant logs with credentials removed.
- [Request a feature](https://github.com/H0NEYP0T-466/AGON/issues/new?template=feature_request.yml). Describe the problem, a concrete example and how to tell whether the change works. Mention alternatives and any effects on existing replays or benchmarks.

## 🛠️ Set up a fork

[Fork AGON](https://github.com/H0NEYP0T-466/AGON/fork), then replace `YOUR-USERNAME` and `my-change` below. On Linux, use Python 3.12, uv, GNU Make, g++ with C++17 support, Node.js 22.12+ and npm. See the [dependency list](docs/DEPENDENCIES.md) for package versions.

```bash
git clone https://github.com/YOUR-USERNAME/AGON.git
cd AGON
git switch -c my-change
make install
make build
make start
```

Open [AGON locally](http://127.0.0.1:8126). The included checkpoints run on CPU. You can test the app without retraining or a Kaggle account. For frontend hot reload, keep the server running and run `cd frontend && npm run dev` in another terminal.

## 🧪 Check your changes

Run commands from the repository root. Match the surrounding code, keep TypeScript strict and limit formatting changes to the files you edited.

| Change | Checks |
| --- | --- |
| Python | Run `.venv/bin/ruff check` and `.venv/bin/ruff format --check` with the edited paths. Address any new findings. |
| Frontend | Run `(cd frontend && npx prettier --check src)` and `make build`. |
| Game logic, API or UI | Add or update a regression test in [tests](tests/) and run `make test` for pytest and TypeScript checks. |
| Gameplay or model behavior | Compare the same seeds, settings and checkpoints before and after. For a benchmark claim, include the seed range, metric and number of episodes. |

For a browser check, rebuild the frontend, keep `make start` running and install Chromium once with `.venv/bin/playwright install chromium`. In a second terminal, run the target for the screen you changed.

| Screen | Target |
| --- | --- |
| Velocity | `make browser` |
| Tank Arena | `make tank-browser` |
| Hide & Seek | `make hide-browser` for seekers or `make flee-browser` for hiders |
| Sequence Vault | `make vault-browser` |
| Shared game settings | `make settings-browser` |

Browser checks can regenerate tracked screenshots in `runs/`. Review `git status` and stage only the intended files.

## 📬 Open a pull request

1. Update the [user guide](docs/GUIDE.md) for changed controls or setup. For changes to observations, actions, rewards or evaluation, update the relevant game guide and flag any incompatible checkpoints. If training code changed, check the [notebook instructions](docs/GUIDE.md#training-notebooks).
2. Review `git diff --cached`, commit your staged changes and run `git push -u origin my-change`.
3. Open a pull request from your fork to `H0NEYP0T-466/AGON` on `main`. Link the issue, explain the change and list the checks you ran. Include a screenshot or short recording for visible changes.
