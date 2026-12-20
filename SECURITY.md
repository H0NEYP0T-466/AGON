# 🛡️ AGON security policy

## 📬 Report a vulnerability privately

Email [fezan1029@gmail.com](mailto:fezan1029@gmail.com?subject=AGON%20security%20report) with the subject **AGON security report**. Keep the details out of public issues, pull requests and replay attachments.

Please include the following information.

- The affected commit or download, operating system and relevant Python, Node.js or browser version.
- The component involved, such as an API endpoint, a WebSocket, a notebook, a checkpoint or an archive importer.
- The smallest set of steps that reproduces the problem on a machine you control, what you observed and who could be affected.
- Any relevant logs with credentials, cookies, private paths and personal information removed. Describe suspicious files before sending them.

If a credential has already been exposed, revoke it with the issuing service. Omit the credential itself from the report.

## 🔎 How reports are handled

Maintenance focuses on the latest `main` branch. Include the original version if you found the issue in an older download so the maintainer can check both versions.

The maintainer will acknowledge the report by email, try to reproduce it and assess its impact. For a confirmed issue, the maintainer will coordinate a fix, a regression check and disclosure timing with the reporter. Please say whether you would like public credit.

## 🧰 Running AGON locally

- `make start` binds the app to `127.0.0.1:8126` by default. Keep the FastAPI and Vite development servers local.
- Use checkpoints, training archives and notebooks from sources you trust. A checksum stored inside an archive can detect a changed file, but it cannot identify who supplied the archive.
- Keep Kaggle credentials out of notebook cells, terminal logs, screenshots and exported ZIPs. Review notebook metadata before submitting a training run.

For ordinary setup and gameplay bugs, use the [bug report form](https://github.com/H0NEYP0T-466/AGON/issues/new?template=bug_report.yml).
