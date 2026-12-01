import numpy as np
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

METHODS = ("user", "item", "content", "hybrid")
DEFAULT_WEIGHTS = (0.35, 0.35, 0.30)


def top_indices(scores, k):
    return np.argsort(-scores, kind="stable")[:k]


def ranking_metrics(ranked, relevant, k):
    gains = [int(item in relevant) / np.log2(position + 2)
             for position, item in enumerate(ranked[:k])]
    hits = sum(item in relevant for item in ranked[:k])
    ideal = sum(1 / np.log2(i + 2) for i in range(min(k, len(relevant))))
    return [hits / k, hits / len(relevant) if relevant else 0,
            sum(gains) / ideal if ideal else 0]


class MovieEngine:
    def __init__(self, train, movies):
        self.movies = movies.reset_index(drop=True)
        self.users = {key: index for index, key in enumerate(sorted(train.userId.unique()))}
        self.items = {key: index for index, key in enumerate(self.movies.movieId)}
        shape = (len(self.users), len(self.items))
        coords = (train.userId.map(self.users), train.movieId.map(self.items))
        self.ratings = csr_matrix((train.rating.to_numpy(dtype=np.float32), coords), shape=shape)
        likes = train[train.rating >= 4]
        coords = (likes.userId.map(self.users), likes.movieId.map(self.items))
        self.likes = csr_matrix((np.ones(len(likes), dtype=np.float32), coords), shape=shape)
        self.user_vectors = normalize(self.likes)
        self.item_vectors = normalize(self.likes.T.tocsr())
        self.vectorizer = TfidfVectorizer(token_pattern=r"(?u)[\w-]+", dtype=np.float32)
        self.content = self.vectorizer.fit_transform(self.movies.genres.str.replace("|", " ", regex=False))
        self.popularity = np.asarray(self.likes.sum(axis=0)).ravel()

    def recommend(self, user_id=None, genres=(), method="hybrid", weights=DEFAULT_WEIGHTS, k=10):
        user = self.users.get(user_id)
        content_scores = np.zeros(len(self.movies), dtype=np.float32)
        seen = []
        if genres:
            preference = self.vectorizer.transform([" ".join(genres)])
            content_scores = (self.content @ preference.T).toarray().ravel()
        if user is None:
            scores = content_scores
        else:
            seen = self.ratings[user].indices
            liked = self.likes[user].indices
            if len(liked):
                profile = normalize(csr_matrix(self.content[liked].sum(axis=0)))
                content_scores = (self.content @ profile.T).toarray().ravel() + content_scores
            if method == "content":
                scores = content_scores
            else:
                similarities = (self.user_vectors @ self.user_vectors[user].T).toarray().ravel()
                similarities[user] = 0
                neighbor_ids = top_indices(similarities, 40)
                user_scores = np.asarray(self.likes[neighbor_ids].T @ similarities[neighbor_ids]).ravel()
                # Sum normalized liked-item vectors before a single sparse product.
                profile = csr_matrix(self.item_vectors[liked].sum(axis=0))
                item_scores = (self.item_vectors @ profile.T).toarray().ravel()

                components = [user_scores, item_scores, content_scores]
                if method == "hybrid":
                    if len(weights) != 3 or min(weights) < 0 or sum(weights) <= 0:
                        raise ValueError("Supply three nonnegative weights with a positive sum.")
                    scores = sum(weight * values / max(float(values.max()), 1e-9)
                                 for weight, values in zip(weights, components))
                else:
                    scores = components[METHODS.index(method)]
        order = np.lexsort((np.arange(len(scores)), -self.popularity, -scores))
        return order[~np.isin(order, seen)][:k]
