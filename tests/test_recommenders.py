"""Tests for the three recommender models and the CLI."""

from __future__ import annotations

import pytest

from movie_recommender import (
    CollaborativeRecommender,
    ContentRecommender,
    HybridRecommender,
    load_movies,
    load_ratings,
)
from movie_recommender.cli import main as cli_main


@pytest.fixture(scope="module")
def data():
    return load_ratings()


def test_dataset_loads_cleanly(data):
    assert data.n_movies() == 30
    assert data.n_users() == 20
    assert data.n_ratings() >= 100
    assert set(data.movies.columns) >= {"movie_id", "title", "genres", "description"}
    assert set(data.ratings.columns) >= {"user_id", "movie_id", "rating"}


def test_collaborative_recommends_genre_consistent_movies(data):
    """User 1 is an action/sci-fi fan; their top CF picks should not be horror."""
    model = CollaborativeRecommender(n_factors=6, random_state=0).fit(data.ratings)
    recs = model.recommend(user_id=1, n=5)
    assert recs, "no recommendations returned"
    horror_ids = set(data.movies[data.movies["genres"].str.contains("Horror")]["movie_id"])
    rec_ids = {mid for mid, _ in recs}
    # at least 4 of the top 5 should not be horror
    assert len(rec_ids & horror_ids) <= 1


def test_collaborative_predict_score_is_in_rating_range(data):
    model = CollaborativeRecommender(random_state=0).fit(data.ratings)
    score = model.predict_score(user_id=1, movie_id=2)
    # ratings are 1..5; allow some slack from the linear decomposition
    assert 0.0 <= score <= 6.0


def test_collaborative_excludes_already_rated(data):
    model = CollaborativeRecommender(random_state=0).fit(data.ratings)
    already_rated = set(data.ratings[data.ratings["user_id"] == 1]["movie_id"])
    recs = model.recommend(user_id=1, n=10)
    assert not (set(mid for mid, _ in recs) & already_rated)


def test_content_similar_to_matrix_returns_sci_fi(data):
    model = ContentRecommender().fit(data.movies)
    # The Matrix is movie_id=1, an action/sci-fi film; its neighbors should be too
    sims = model.similar_to(1, n=3)
    assert sims, "no similar movies returned"
    sci_fi_ids = set(data.movies[data.movies["genres"].str.contains("Sci-Fi")]["movie_id"])
    rec_ids = {mid for mid, _ in sims}
    # at least 2 of the top 3 neighbors should be sci-fi
    assert len(rec_ids & sci_fi_ids) >= 2


def test_content_recommend_for_action_fan(data):
    model = ContentRecommender().fit(data.movies)
    recs = model.recommend(data.ratings, user_id=1, n=5)
    assert recs
    seen = set(data.ratings[data.ratings["user_id"] == 1]["movie_id"])
    assert not (set(mid for mid, _ in recs) & seen)


def test_hybrid_combines_both_models(data):
    movies = load_movies()
    hybrid = HybridRecommender(cf_weight=0.5, n_factors=6, random_state=0).fit(movies, data.ratings)
    recs = hybrid.recommend(user_id=6, n=5)  # user 6 is a drama/romance fan
    assert recs
    drama_ids = set(data.movies[data.movies["genres"].str.contains("Drama|Romance")]["movie_id"])
    rec_ids = {mid for mid, _ in recs}
    assert len(rec_ids & drama_ids) >= 3


def test_hybrid_weight_validation():
    with pytest.raises(ValueError):
        HybridRecommender(cf_weight=1.5)


def test_cli_recommend_hybrid(capsys):
    rc = cli_main(["recommend", "--user", "1", "--n", "3", "--method", "hybrid"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "1." in out  # ranked output


def test_cli_similar_by_title(capsys):
    rc = cli_main(["similar", "--movie", "Matrix", "--n", "3"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "resolved" in out


def test_cli_info(capsys):
    rc = cli_main(["info"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "movies:" in out
    assert "ratings:" in out
