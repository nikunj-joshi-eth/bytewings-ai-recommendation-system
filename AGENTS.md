# movie recommendation

Run `.\setup.ps1` then `.\run.ps1 test` in PowerShell. Keep unit tests independent of downloads and local model artifacts. Use `.\run.ps1 pipeline` only for intentional experiments.

Preserve the seeded user sample and global time cutoff when comparing ranking metrics. Keep MovieLens data and engine.joblib local. Only load trusted artifacts and refresh reports from measured runs.
