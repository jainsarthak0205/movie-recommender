"""Weighted hybrid of collaborative + content-based recommenders."""

from __future__ import annotations

import pandas as pd

from .collaborative import CollaborativeRecommender
from .content import ContentRecommender


def _normalize(scores: dict[int, float]) -> dict[int, float]:
    if not scores:
        return scores
    values = list(scores.values())
    lo = min(values)
    hi = max(values)
    if hi == lo:
        return {k: 1.0 for k in scores}
    return {k: (v - lo) / (hi - lo) for k, v in scores.items()}


class HybridRecommender:
    """Linear blend of collaborative and content-based scores.

    Parameters
    ----------
    cf_weight : float
        Weight on the collaborative-filtering score (in [0, 1]). The
        content score gets ``1 - cf_weight``. Both are min-max
        normalized before blending so the scales are comparable.
    """

    def __init__(self, cf_weight: float = 0.6, n_factors: int = 8, random_state: int = 0) -> None:
        if not 0.0 <= cf_weight <= 1.0:
            raise ValueError("cf_weight must be in [0, 1]")
        self.cf_weight = cf_weight
        self.collaborative = CollaborativeRecommender(n_factors=n_factors, random_state=random_state)
        self.content = ContentRecommender()
        self.ratings_: pd.DataFrame | None = None

    def fit(self, movies: pd.DataFrame, ratings: pd.DataFrame) -> "HybridRecommender":
        self.collaborative.fit(ratings)
        self.content.fit(movies)
        self.ratings_ = ratings
        return self

    def recommend(self, user_id: int, n: int = 10) -> list[tuple[int, float]]:
        if self.ratings_ is None:
            raise RuntimeError("call fit() first")

        # pull a generous candidate set from each model so the blend has room to work
        candidate_n = max(n * 5, 20)
        cf = dict(self.collaborative.recommend(user_id, n=candidate_n))
        cb = dict(self.content.recommend(self.ratings_, user_id=user_id, n=candidate_n))

        cf_norm = _normalize(cf)
        cb_norm = _normalize(cb)
        all_ids = set(cf_norm) | set(cb_norm)
        blended: list[tuple[int, float]] = []
        for mid in all_ids:
            cf_s = cf_norm.get(mid, 0.0)
            cb_s = cb_norm.get(mid, 0.0)
            score = self.cf_weight * cf_s + (1.0 - self.cf_weight) * cb_s
            blended.append((int(mid), float(score)))
        blended.sort(key=lambda x: x[1], reverse=True)
        return blended[:n]
