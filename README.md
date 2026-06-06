# movie-recommender

Three recommendation algorithms in one small package:

1. **Collaborative filtering** — matrix factorization via TruncatedSVD on
   a user-item rating matrix.
2. **Content-based filtering** — TF-IDF over genres + descriptions with
   cosine similarity.
3. **Hybrid** — a min-max-normalized linear blend of the two.

Ships with a tiny but coherent bundled dataset (30 movies × 20 users ×
~160 ratings) so it works completely offline. Plug in your own ratings
to scale it up.

## Install

```bash
pip install -r requirements.txt        # or: pip install -e .
pip install -r requirements-dev.txt    # for tests
```

## Quick start

Top 5 hybrid recommendations for user 1 (an action/sci-fi fan):

```bash
python -m movie_recommender recommend --user 1 --n 5
#  1. (1.000) Blade Runner 2049
#  2. (0.731) Mad Max Fury Road
#  3. (0.612) 21 Jump Street
#  ...
```

Try a different model:

```bash
python -m movie_recommender recommend --user 6 --method cf       # collaborative only
python -m movie_recommender recommend --user 11 --method content # content-based only
```

Find movies similar to a given one (lookup by title substring or id):

```bash
python -m movie_recommender similar --movie "Matrix" --n 5
python -m movie_recommender similar --movie 23 --n 5            # The Conjuring
```

Dataset summary:

```bash
python -m movie_recommender info
# movies:  30
# users:   20
# ratings: 161
# density: 0.268
```

## Python API

```python
from movie_recommender import (
    load_ratings,
    CollaborativeRecommender,
    ContentRecommender,
    HybridRecommender,
)

data = load_ratings()

cf = CollaborativeRecommender(n_factors=8).fit(data.ratings)
top = cf.recommend(user_id=1, n=5)
print(top)
# -> [(6, 4.81), (5, 4.55), (4, 4.41), ...]

hybrid = HybridRecommender(cf_weight=0.6).fit(data.movies, data.ratings)
print(hybrid.recommend(user_id=1, n=5))
```

## Algorithms in 30 seconds

- **CollaborativeRecommender** builds a (mean-centered) user-item
  matrix, decomposes it with `TruncatedSVD` to ``n_factors`` latent
  factors, and predicts a rating as `user_mean + U[i] · V[:, j]`. The
  matrix is sparse, so SVD captures the dominant taste patterns even
  with only ~160 ratings.
- **ContentRecommender** concatenates each movie's genres and
  description into a single document, TF-IDFs them with unigrams +
  bigrams, and ranks neighbors by cosine similarity. The user-level
  recommendation is a similarity-weighted average over the movies the
  user rated ≥ 4 stars.
- **HybridRecommender** asks each underlying model for a candidate
  set, min-max-normalizes each into [0, 1], and blends them with a
  user-configurable weight (`cf_weight`, default `0.6`).

## Bundled dataset

[`movie_recommender/data/movies.csv`](movie_recommender/data/movies.csv)
and [`movie_recommender/data/ratings.csv`](movie_recommender/data/ratings.csv).
30 movies span Action/Sci-Fi, Drama/Romance, Comedy, and Horror. 20
users have intentionally distinct preferences so collaborative filtering
has a strong signal even at this scale.

## Tests

```bash
pytest
```

The tests verify that each model produces genre-consistent picks (a
sci-fi fan doesn't get horror; a drama fan doesn't get action), that
already-rated movies are excluded, and that the CLI works end-to-end.

## License

MIT — see [LICENSE](LICENSE).
