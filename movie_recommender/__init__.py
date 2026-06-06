"""movie_recommender — collaborative filtering, content-based, and hybrid recommenders."""

from .dataset import load_ratings, load_movies, MovieData
from .collaborative import CollaborativeRecommender
from .content import ContentRecommender
from .hybrid import HybridRecommender

__all__ = [
    "load_ratings",
    "load_movies",
    "MovieData",
    "CollaborativeRecommender",
    "ContentRecommender",
    "HybridRecommender",
]
__version__ = "0.1.0"
