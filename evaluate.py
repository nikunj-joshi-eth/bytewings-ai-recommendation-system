import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from engine import METHODS, ranking_metrics
from prepare import DATA
from train import MODEL


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--users", type=int, default=200)
    args = parser.parse_args()
    engine = joblib.load(MODEL)
    test = pd.read_csv(DATA / "test.csv")
    targets = test[test.rating >= 4].groupby("userId").movieId.agg(list)
    users = np.random.default_rng(42).choice(targets.index, min(args.users, len(targets)), replace=False)
    if len(users) == 0:
        raise ValueError("No eligible evaluation users.")
    results = {}
    for method in METHODS:
        samples = []
        for user in users:
            ranked = engine.movies.iloc[engine.recommend(user, method=method)].movieId.tolist()
            samples.append(ranking_metrics(ranked, set(targets[user]), 10))
        results[method] = dict(zip(("precision@10", "recall@10", "ndcg@10"), np.mean(samples, axis=0)))
    report = dict(users=len(users), catalog=len(engine.movies), relevance="held-out ratings >= 4",
                  metrics=results)
    Path("reports/evaluation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
