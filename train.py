from pathlib import Path

import joblib
import pandas as pd

from engine import MovieEngine
from prepare import DATA, DTYPES

MODEL = Path("artifacts/engine.joblib")


def main():
    engine = MovieEngine(pd.read_csv(DATA / "train.csv", dtype=DTYPES),
                         pd.read_csv(DATA / "movies.csv"))
    MODEL.parent.mkdir(exist_ok=True)
    joblib.dump(engine, MODEL, compress=3)
    print(f"Saved {MODEL}")


if __name__ == "__main__":
    main()
