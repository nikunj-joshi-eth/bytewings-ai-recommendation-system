import pandas as pd
import pytest

from engine import MovieEngine, ranking_metrics


def test_ranking_metrics():
    assert ranking_metrics([7, 9], {7}, 2) == [0.5, 1, 1]


def test_seen_items_and_cold_start():
    movies = pd.DataFrame({"movieId": [1, 2, 3], "genres": ["Comedy", "Drama", "Drama"]})
    train = pd.DataFrame({"userId": [7, 8, 8], "movieId": [1, 1, 2], "rating": [5, 5, 4]})
    engine = MovieEngine(train, movies)
    assert 0 not in engine.recommend(7)
    assert engine.recommend(genres=["Drama"])[0] == 1
    with pytest.raises(ValueError):
        engine.recommend(7, weights=(0, 0, 0))
