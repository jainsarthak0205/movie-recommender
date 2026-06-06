"""Content-based filtering using TF-IDF on genres + description."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def _movie_to_text(row: pd.Series) -> str:
    # genres are pipe-separated; lowercase and join with the description
    genres = str(row.get("genres", "")).replace("|", " ").lower()
    description = str(row.get("description", "")).lower()
    return f"{genres} {description}"


class ContentRecommender:
    """Recommend movies similar to ones the user has rated highly.

    Builds a TF-IDF representation of each movie from its genres and
    description, computes cosine similarity, and recommends movies whose
    weighted similarity to the user's top-rated movies is highest.
    """

    def __init__(self, min_df: int = 1, ngram_range: tuple[int, int] = (1, 2)) -> None:
        self.min_df = min_df
        self.ngram_range = ngram_range
        self.movies_: pd.DataFrame | None = None
        self.movie_id_to_idx_: dict[int, int] = {}
        self.tfidf_: np.ndarray | None = None
        self.similarity_: np.ndarray | None = None

    def fit(self, movies: pd.DataFrame) -> "ContentRecommender":
        self.movies_ = movies.reset_index(drop=True).copy()
        texts = [_movie_to_text(row) for _, row in self.movies_.iterrows()]
        vectorizer = TfidfVectorizer(min_df=self.min_df, ngram_range=self.ngram_range, sublinear_tf=True)
        self.tfidf_ = vectorizer.fit_transform(texts).toarray()
        self.similarity_ = cosine_similarity(self.tfidf_)
        self.movie_id_to_idx_ = {
            int(mid): i for i, mid in enumerate(self.movies_["movie_id"].tolist())
        }
        return self

    def similar_to(self, movie_id: int, n: int = 5) -> list[tuple[int, float]]:
        """Return ``n`` movies most similar to ``movie_id`` (excluding itself)."""
        if self.similarity_ is None:
            raise RuntimeError("call fit() first")
        if movie_id not in self.movie_id_to_idx_:
            return []
        i = self.movie_id_to_idx_[movie_id]
        sims = self.similarity_[i].copy()
        sims[i] = -np.inf
        order = np.argsort(-sims)
        movies = self.movies_["movie_id"].to_numpy()
        return [(int(movies[j]), float(sims[j])) for j in order[:n]]

    def recommend(
        self,
        user_ratings: pd.DataFrame,
        *,
        user_id: int,
        n: int = 10,
        min_rating: float = 4.0,
    ) -> list[tuple[int, float]]:
        """Recommend movies for a user based on what they've already rated highly."""
        if self.similarity_ is None or self.movies_ is None:
            raise RuntimeError("call fit() first")
        user = user_ratings[user_ratings["user_id"] == user_id]
        if user.empty:
            return []
        liked = user[user["rating"] >= min_rating]
        if liked.empty:
            # fall back to the highest-rated movie the user touched
            liked = user.sort_values("rating", ascending=False).head(1)

        score = np.zeros(len(self.movies_), dtype=float)
        total_weight = 0.0
        for movie_id, rating in liked[["movie_id", "rating"]].itertuples(index=False):
            if int(movie_id) not in self.movie_id_to_idx_:
                continue
            idx = self.movie_id_to_idx_[int(movie_id)]
            weight = float(rating)
            score += weight * self.similarity_[idx]
            total_weight += weight
        if total_weight > 0:
            score /= total_weight

        # exclude already-rated movies
        seen = set(user["movie_id"].astype(int))
        movies = self.movies_["movie_id"].to_numpy()
        candidates = sorted(
            (
                (int(movies[i]), float(score[i]))
                for i in range(len(movies))
                if int(movies[i]) not in seen
            ),
            key=lambda x: x[1],
            reverse=True,
        )
        return candidates[:n]
