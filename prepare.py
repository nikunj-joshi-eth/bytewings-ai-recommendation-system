import json
import zipfile
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import pandas as pd

DATA = Path("data")
URL = "https://files.grouplens.org/datasets/movielens/ml-20m.zip"
DTYPES = {"userId": "int32", "movieId": "int32", "rating": "float32", "timestamp": "int64"}


def main():
    DATA.mkdir(exist_ok=True)
    archive = DATA / "ml-20m.zip"
    if not archive.exists():
        partial = archive.with_suffix(".part")
        urlretrieve(URL, partial)
        partial.replace(archive)
    with zipfile.ZipFile(archive) as source:
        with source.open("ml-20m/ratings.csv") as stream:
            ratings = pd.read_csv(stream, dtype=DTYPES)
        with source.open("ml-20m/movies.csv") as stream:
            movies = pd.read_csv(stream)
    stats = dict(ratings=len(ratings), users=ratings.userId.nunique(),
                 rated_movies=ratings.movieId.nunique(), catalog_movies=len(movies))
    if stats["users"] < 10000 or stats["rated_movies"] < 5000:
        raise ValueError(f"MovieLens source below assignment minimum: {stats}")
    # Use a global cutoff so every evaluation user's history predates all test events.
    cutoff = int(np.quantile(ratings.timestamp, 0.8, method="higher"))
    eligible = np.sort(ratings.loc[ratings.timestamp < cutoff, "userId"].unique())
    users = np.random.default_rng(42).choice(eligible, min(len(eligible), 20000), replace=False)
    sample = ratings[ratings.userId.isin(users)]
    train = sample[sample.timestamp < cutoff]
    catalog = movies[movies.movieId.isin(train.movieId)]
    test = sample[(sample.timestamp >= cutoff) & sample.movieId.isin(catalog.movieId)]
    train.to_csv(DATA / "train.csv", index=False)
    test.to_csv(DATA / "test.csv", index=False)
    catalog.to_csv(DATA / "movies.csv", index=False)
    stats.update(cutoff=cutoff, sample_users=len(users), train_ratings=len(train),
                 eligible_test_ratings=len(test), train_catalog=len(catalog))
    Path("reports").mkdir(exist_ok=True)
    Path("reports/dataset.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(stats)


if __name__ == "__main__":
    main()
