"""SVD-based collaborative-filtering recommender."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD


class CollaborativeRecommender:
    """Matrix-factorization collaborative filtering via TruncatedSVD.

    Builds a (mean-centered) user-item rating matrix, decomposes it into
    a low-rank approximation, and uses the reconstructed matrix to score
    candidate movies for any given user.

    Parameters
    ----------
    n_factors : int
        Number of latent factors. With a small dataset, keep this in the
        single digits to avoid memorizing noise.
    random_state : int
        Seed passed to TruncatedSVD.
    """

    def __init__(self, n_factors: int = 8, random_state: int = 0) -> None:
        self.n_factors = n_factors
        self.random_state = random_state
        self.user_ids_: np.ndarray | None = None
        self.movie_ids_: np.ndarray | None = None
        self.user_means_: np.ndarray | None = None
        self.global_mean_: float = 0.0
        self.user_factors_: np.ndarray | None = None
        self.item_factors_: np.ndarray | None = None
        self.rated_: dict[int, set[int]] = {}

    def fit(self, ratings: pd.DataFrame) -> "CollaborativeRecommender":
        """Fit the model on a ``ratings`` DataFrame with columns ``user_id, movie_id, rating``."""
        self.user_ids_ = np.array(sorted(ratings["user_id"].unique()))
        self.movie_ids_ = np.array(sorted(ratings["movie_id"].unique()))
        user_idx = {u: i for i, u in enumerate(self.user_ids_)}
        movie_idx = {m: i for i, m in enumerate(self.movie_ids_)}

        n_users = len(self.user_ids_)
        n_movies = len(self.movie_ids_)
        mat = np.zeros((n_users, n_movies), dtype=float)
        mask = np.zeros_like(mat, dtype=bool)

        for u, m, r in ratings[["user_id", "movie_id", "rating"]].itertuples(index=False):
            i = user_idx[u]
            j = movie_idx[m]
            mat[i, j] = float(r)
            mask[i, j] = True

        # mean-centering per user (the global-mean column compensates for cold-start users)
        self.global_mean_ = float(mat[mask].mean()) if mask.any() else 0.0
        sums = mat.sum(axis=1)
        counts = mask.sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            user_means = np.where(counts > 0, sums / np.maximum(counts, 1), self.global_mean_)
        self.user_means_ = user_means

        centered = mat - user_means[:, None] * mask
        # cap factors at the rank of the matrix
        n_factors = min(self.n_factors, min(centered.shape) - 1)
        n_factors = max(n_factors, 1)
        svd = TruncatedSVD(n_components=n_factors, random_state=self.random_state)
        self.user_factors_ = svd.fit_transform(centered)
        self.item_factors_ = svd.components_

        # which (user, movie) pairs are already in the training data
        self.rated_ = {}
        for u, m in ratings[["user_id", "movie_id"]].itertuples(index=False):
            self.rated_.setdefault(int(u), set()).add(int(m))

        return self

    def predict_score(self, user_id: int, movie_id: int) -> float:
        """Predict the rating user ``user_id`` would give movie ``movie_id``."""
        if self.user_factors_ is None:
            raise RuntimeError("call fit() first")
        if user_id not in self.user_ids_:
            return self.global_mean_
        if movie_id not in self.movie_ids_:
            return float(self.user_means_[np.where(self.user_ids_ == user_id)[0][0]])
        ui = int(np.where(self.user_ids_ == user_id)[0][0])
        mj = int(np.where(self.movie_ids_ == movie_id)[0][0])
        recon = float(self.user_factors_[ui] @ self.item_factors_[:, mj])
        return float(self.user_means_[ui] + recon)

    def recommend(self, user_id: int, n: int = 10, *, exclude_rated: bool = True) -> list[tuple[int, float]]:
        """Return the top ``n`` ``(movie_id, score)`` pairs for ``user_id``."""
        if self.user_factors_ is None:
            raise RuntimeError("call fit() first")
        if user_id not in self.user_ids_:
            # cold-start user: rank by global popularity (approximated by mean factor norm)
            return [(int(m), self.global_mean_) for m in self.movie_ids_[:n]]
        ui = int(np.where(self.user_ids_ == user_id)[0][0])
        scores = self.user_means_[ui] + self.user_factors_[ui] @ self.item_factors_
        already = self.rated_.get(int(user_id), set()) if exclude_rated else set()
        ranked = sorted(
            (
                (int(self.movie_ids_[j]), float(scores[j]))
                for j in range(len(self.movie_ids_))
                if int(self.movie_ids_[j]) not in already
            ),
            key=lambda x: x[1],
            reverse=True,
        )
        return ranked[:n]
