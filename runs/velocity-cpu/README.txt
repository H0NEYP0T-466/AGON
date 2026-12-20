AGON / Velocity | One training seed per archive. Report across-track variation separately from across-run uncertainty.
summary.csv contains held-out results. episodes.csv contains every test episode. Lap times are in decisions, finishers only.
Each policy folder has config, training updates, validation episodes, numbered step weights, best validation weights, latest resume and three demo replays.
A blank training reward means no episode ended in this update. All reports use actual step numbers, never best as final.
Plots are supplied as PNG and vector PDF. Source is embedded under source/agon. Run python -m agon.experiment --help there from source/.
Resume at a saved update boundary with fresh episodes. See manifest.json for provenance and SHA-256 checksums.
