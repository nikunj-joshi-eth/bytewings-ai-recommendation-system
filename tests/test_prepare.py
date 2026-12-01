import json
import zipfile

import pandas as pd

from prepare import main


def test_global_cutoff_and_source_minimums(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    data = tmp_path / "data"
    data.mkdir()
    with zipfile.ZipFile(data / "ml-20m.zip", "w") as archive:
        early = [f"{i},{i},4,100" for i in range(1, 10001)]
        later = [f"{i},{i + 1},5,200" for i in range(1, 3001)]
        archive.writestr("ml-20m/ratings.csv", "userId,movieId,rating,timestamp\n" + "\n".join(early + later))
        movies = [f"{i},Film {i},Drama" for i in range(1, 10001)]
        archive.writestr("ml-20m/movies.csv", "movieId,title,genres\n" + "\n".join(movies))
    main()
    train = pd.read_csv(data / "train.csv")
    test = pd.read_csv(data / "test.csv")
    assert train.timestamp.max() < test.timestamp.min()
    assert set(test.movieId).issubset(train.movieId)
    stats = json.loads((tmp_path / "reports" / "dataset.json").read_text())
    assert (stats["users"], stats["rated_movies"]) == (10000, 10000)
