"""Bundled dataset loaders."""

from __future__ import annotations

from dataclasses import dataclass
from importlib import resources

import pandas as pd


@dataclass
class MovieData:
    movies: pd.DataFrame
    ratings: pd.DataFrame

    def n_users(self) -> int:
        return int(self.ratings["user_id"].nunique())

    def n_movies(self) -> int:
        return int(self.movies["movie_id"].nunique())

    def n_ratings(self) -> int:
        return int(len(self.ratings))


def _resource(filename: str) -> str:
    return str(resources.files("movie_recommender.data").joinpath(filename))


def load_movies() -> pd.DataFrame:
    """Return the movie catalog as a DataFrame."""
    return pd.read_csv(_resource("movies.csv"))


def load_ratings() -> MovieData:
    """Load both the movie catalog and the ratings into a :class:`MovieData`."""
    movies = load_movies()
    ratings = pd.read_csv(_resource("ratings.csv"))
    return MovieData(movies=movies, ratings=ratings)
