"""Command-line interface for the recommender models."""

from __future__ import annotations

import argparse
import json
import sys

from .collaborative import CollaborativeRecommender
from .content import ContentRecommender
from .dataset import load_ratings
from .hybrid import HybridRecommender


def _title_for(data, movie_id: int) -> str:
    row = data.movies[data.movies["movie_id"] == movie_id]
    if row.empty:
        return f"<unknown movie {movie_id}>"
    return str(row.iloc[0]["title"])


def _print_recs(data, recs, *, score_label: str, as_json: bool) -> None:
    if as_json:
        for movie_id, score in recs:
            print(json.dumps({"movie_id": int(movie_id), "title": _title_for(data, movie_id), score_label: round(float(score), 4)}))
    else:
        for rank, (movie_id, score) in enumerate(recs, start=1):
            print(f"{rank:>2}. ({score:.3f}) {_title_for(data, movie_id)}")


def _cmd_recommend(args: argparse.Namespace) -> int:
    data = load_ratings()
    method = args.method
    if method == "cf":
        model = CollaborativeRecommender(n_factors=args.n_factors).fit(data.ratings)
        recs = model.recommend(args.user, n=args.n)
        score_label = "predicted_rating"
    elif method == "content":
        model = ContentRecommender().fit(data.movies)
        recs = model.recommend(data.ratings, user_id=args.user, n=args.n)
        score_label = "similarity"
    elif method == "hybrid":
        model = HybridRecommender(cf_weight=args.cf_weight, n_factors=args.n_factors).fit(data.movies, data.ratings)
        recs = model.recommend(args.user, n=args.n)
        score_label = "blended_score"
    else:
        print(f"unknown method {method!r}", file=sys.stderr)
        return 2
    if not recs:
        print(f"no recommendations for user {args.user}", file=sys.stderr)
        return 1
    _print_recs(data, recs, score_label=score_label, as_json=args.json)
    return 0


def _cmd_similar(args: argparse.Namespace) -> int:
    data = load_ratings()
    model = ContentRecommender().fit(data.movies)
    # accept either a movie_id (int) or a title substring
    movie_id: int | None
    try:
        movie_id = int(args.movie)
    except ValueError:
        matches = data.movies[data.movies["title"].str.contains(args.movie, case=False, na=False)]
        if matches.empty:
            print(f"no movie matches {args.movie!r}", file=sys.stderr)
            return 1
        movie_id = int(matches.iloc[0]["movie_id"])
        print(f"# resolved '{args.movie}' -> {_title_for(data, movie_id)} (id {movie_id})")
    recs = model.similar_to(movie_id, n=args.n)
    if not recs:
        print(f"no neighbors for {movie_id}", file=sys.stderr)
        return 1
    _print_recs(data, recs, score_label="similarity", as_json=args.json)
    return 0


def _cmd_info(args: argparse.Namespace) -> int:
    data = load_ratings()
    print(f"movies:  {data.n_movies()}")
    print(f"users:   {data.n_users()}")
    print(f"ratings: {data.n_ratings()}")
    print(f"density: {data.n_ratings() / (data.n_movies() * data.n_users()):.3f}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="movie-recommender",
        description="Recommend movies via collaborative filtering, content-based, or hybrid models.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_rec = sub.add_parser("recommend", help="recommend top-N movies for a user")
    p_rec.add_argument("--user", type=int, required=True, help="user id")
    p_rec.add_argument("--n", type=int, default=10, help="number of recommendations")
    p_rec.add_argument(
        "--method",
        choices=("cf", "content", "hybrid"),
        default="hybrid",
        help="recommender model to use",
    )
    p_rec.add_argument("--n-factors", type=int, default=8, help="SVD factors for CF")
    p_rec.add_argument("--cf-weight", type=float, default=0.6, help="hybrid blend weight on CF")
    p_rec.add_argument("--json", action="store_true", help="JSON-line output")
    p_rec.set_defaults(func=_cmd_recommend)

    p_sim = sub.add_parser("similar", help="find movies similar to a given one")
    p_sim.add_argument("--movie", required=True, help="movie id or title substring")
    p_sim.add_argument("--n", type=int, default=5)
    p_sim.add_argument("--json", action="store_true")
    p_sim.set_defaults(func=_cmd_similar)

    p_inf = sub.add_parser("info", help="dataset stats")
    p_inf.set_defaults(func=_cmd_info)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
