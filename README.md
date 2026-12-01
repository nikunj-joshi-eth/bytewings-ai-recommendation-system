# Hybrid Movie Recommendations

An independent implementation of the ByteWings Artificial Intelligence internship assignment specifications.

[MovieLens 20M](https://files.grouplens.org/datasets/movielens/ml-20m-README.html) documents 138,493 users, 27,278 movies and 20,000,263 ratings. Preparation checks rating-file cardinalities against the assignment minimums and writes observed source and sample counts.

## Windows quick start

Use 64-bit Python 3.11 or 3.12 and PowerShell from this repository. Pass the exact executable path to `setup.ps1` if multiple Python versions are installed.

```powershell
.\setup.ps1
.\run.ps1 pipeline
.\run.ps1 test
.\run.ps1 dashboard -Port 8503
```

Open `http://127.0.0.1:8503`. The pipeline can also be run as separate `prepare`, `train` and `evaluate` steps.

## Artifacts and reports

Datasets and model artifacts are cached locally in `data/` and `artifacts/`. The evaluation scripts write measured results under `reports/`. See [verification status](reports/STATUS.md) for this checkout and [architecture](ARCHITECTURE.md) for experimental design.

The MIT license covers original project code only. Third-party data, pretrained weights and dependencies retain their own terms.


## Reproduce the measured run

Run `run.ps1 pipeline` to download MovieLens 20M, apply the seeded 20,000-user sampling and global time cutoff, fit the sparse engine, and evaluate 200 users at K=10. If you already have the GroupLens archive, place it at `data/ml-20m.zip` before running the pipeline. The generated engine is `artifacts/engine.joblib`.
