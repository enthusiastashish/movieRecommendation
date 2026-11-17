"""HTTP adapter for the existing CinemaLens recommendation pipeline."""

from __future__ import annotations

import json
import math
import random
import os
import urllib.parse
import urllib.request
from datetime import date
from pathlib import Path
from typing import Any
from uuid import uuid4

import pandas as pd
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from scripts.conversation.conversation_manager import ConversationManager
from scripts.conversation.intent_schema import ConversationAction, IntentType, RecommendationIntent
from scripts.recommendation_engine import load_catalogue
from scripts.recommendation_service import recommend_movies
from scripts.user_taste_learner import (
    load_profile, load_rating_history, save_profile, save_rating_history,
    update_from_rating,
)


ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")
CATALOGUE_PATH = ROOT / "data" / "processed" / "recommendation_catalogue.csv"
POSTERS_PATH = ROOT / "data" / "processed" / "movie_posters.csv"
WATCHED_PATH = ROOT / "data" / "processed" / "watched_movies.json"
SURPRISE_PATH = ROOT / "data" / "processed" / "surprise_catalogue.json"
SURPRISE_HISTORY_PATH = ROOT / "data" / "processed" / "surprise_history.json"
JOURNALS_PATH = ROOT / "data" / "journals" / "journals.json"
JOURNAL_ARTICLES = ROOT / "data" / "journals" / "articles"

app = FastAPI(title="CinemaLens API", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

sessions: dict[str, ConversationManager] = {}
home_seen_titles: dict[str, set[str]] = {}


class ChatRequest(BaseModel):
    session_id: str | None = Field(default=None, max_length=128)
    message: str = Field(min_length=1, max_length=1000)


class SessionRequest(BaseModel):
    session_id: str | None = Field(default=None, max_length=128)


class WatchedRequest(SessionRequest):
    movie_id: int


class RatingRequest(WatchedRequest):
    rating: int = Field(ge=1, le=5)


class BatchRatingItem(BaseModel):
    movie_id: int
    rating: int = Field(ge=1, le=5)


class BatchRatingRequest(SessionRequest):
    ratings: list[BatchRatingItem] = Field(min_length=1)


def _clean(value: Any) -> Any:
    """Make pandas/numpy values safe for JSON responses."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    if hasattr(value, "item"):
        value = value.item()
    return value


def _poster_lookup() -> dict[int, str]:
    posters = pd.read_csv(POSTERS_PATH)
    verified = posters[posters["image_verified"].astype(str).str.casefold() == "true"]
    return {
        int(row.movie_id): row.poster_url
        for row in verified.itertuples()
        if isinstance(row.poster_url, str) and row.poster_url.strip()
    }


def _tmdb_get(path: str, params: dict[str, str] | None = None) -> dict:
    token = os.getenv("TMDB_ACCESS_TOKEN")
    if not token:
        raise RuntimeError("TMDB_ACCESS_TOKEN is not configured.")
    query = urllib.parse.urlencode(params or {})
    url = f"https://api.themoviedb.org/3{path}?{query}"
    request = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}", "accept": "application/json"})
    with urllib.request.urlopen(request, timeout=15) as response:
        return json.loads(response.read().decode("utf-8"))


def _movie_payload(movie: dict[str, Any], posters: dict[int, str]) -> dict[str, Any]:
    item = {key: _clean(value) for key, value in movie.items()}
    movie_id = item.get("movie_id")
    try:
        item["poster_url"] = posters.get(int(movie_id))
    except (TypeError, ValueError):
        item["poster_url"] = None
    genres = item.get("genres")
    item["genres"] = [genre.strip() for genre in str(genres).split(";") if genre.strip()] if genres else []
    explanations = item.get("explanations", [])
    item["explanations"] = explanations if isinstance(explanations, list) else []
    return item


def _manager_for(session_id: str | None) -> tuple[str, ConversationManager]:
    resolved_id = session_id or str(uuid4())
    if resolved_id not in sessions:
        sessions[resolved_id] = ConversationManager()
    return resolved_id, sessions[resolved_id]


def _watched_ids() -> set[int]:
    if not WATCHED_PATH.exists():
        return set()
    with open(WATCHED_PATH, encoding="utf-8") as file:
        return {int(movie_id) for movie_id in json.load(file)}


def _save_watched(movie_ids: set[int]) -> None:
    with open(WATCHED_PATH, "w", encoding="utf-8") as file:
        json.dump(sorted(movie_ids), file, indent=2)


def _surprise_history() -> set[str]:
    """Read the durable Surprise Me history without making discovery fragile."""
    if not SURPRISE_HISTORY_PATH.exists():
        return set()
    try:
        with open(SURPRISE_HISTORY_PATH, encoding="utf-8") as file:
            history = json.load(file)
    except (OSError, json.JSONDecodeError):
        return set()
    return {str(movie_id) for movie_id in history if isinstance(movie_id, (str, int))}


def _save_surprise_history(history: set[str]) -> None:
    with open(SURPRISE_HISTORY_PATH, "w", encoding="utf-8") as file:
        json.dump(sorted(history), file, indent=2)


def _home_recommendations(session_id: str, next_set: bool = False) -> list[dict[str, Any]]:
    seen = home_seen_titles.setdefault(session_id, set())
    intent = RecommendationIntent(
        intent=IntentType.RECOMMEND_MOVIES,
        action=ConversationAction.SEARCH,
    )
    # Fetch a wider real candidate set, then remove watched titles without
    # altering the recommendation algorithm.
    results = recommend_movies(intent=intent, top_n=30, previously_recommended_titles=list(seen) if next_set else [])
    watched = _watched_ids()
    posters = _poster_lookup()
    movies = []
    for movie in results.to_dict("records"):
        if int(movie["movie_id"]) in watched:
            continue
        movies.append(_movie_payload(movie, posters))
        if len(movies) == 5:
            break
    if next_set:
        seen.update(movie["title"] for movie in movies)
    else:
        home_seen_titles[session_id] = {movie["title"] for movie in movies}
    return movies


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/surprise")
def surprise(exclude_id: str | None = None) -> dict[str, Any]:
    """Select from the bundled, manually verified IMDb discovery catalogue."""
    with open(SURPRISE_PATH, encoding="utf-8") as file:
        candidates = [movie for movie in json.load(file) if float(movie["imdb_rating"]) > 8.0]
    seen = _surprise_history()
    remaining = [movie for movie in candidates if movie["id"] not in seen and movie["id"] != exclude_id]
    if not remaining:
        raise HTTPException(
            status_code=404,
            detail="You have seen every available Surprise Me pick. Add more verified titles to the curated catalogue to continue.",
        )
    selected = random.choice(remaining)
    _save_surprise_history(seen | {selected["id"]})
    return selected


@app.get("/api/explore")
def explore_movies() -> dict[str, list[dict[str, Any]]]:
    today = date.today().isoformat()
    try:
        genres = {item["id"]: item["name"] for item in _tmdb_get("/genre/movie/list", {"language": "en-US"}).get("genres", [])}
        results = _tmdb_get("/discover/movie", {
            "language": "en-US",
            "sort_by": "popularity.desc",
            "primary_release_date.gte": "2024-01-01",
            "primary_release_date.lte": today,
            "vote_count.gte": 500,
            "vote_average.gte": 6.5,
            "include_adult": "false",
            "page": "1",
        }).get("results", [])
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Explore More is unavailable: {exc}") from exc
    released_movies = [movie for movie in results if movie.get("release_date") and movie["release_date"] <= today]
    return {"movies": [{"id": str(movie["id"]), "title": movie.get("title") or movie.get("original_title"), "release_date": movie.get("release_date"), "genres": [genres.get(g, "") for g in movie.get("genre_ids", []) if genres.get(g)], "synopsis": movie.get("overview"), "poster_url": f"https://image.tmdb.org/t/p/w500{movie['poster_path']}" if movie.get("poster_path") else None} for movie in released_movies]}


@app.get("/api/journals")
def journals() -> dict[str, list[dict]]:
    with open(JOURNALS_PATH, encoding="utf-8") as file:
        return {"journals": json.load(file)}


@app.get("/api/journals/{slug}")
def journal(slug: str) -> dict:
    with open(JOURNALS_PATH, encoding="utf-8") as file:
        entries = json.load(file)
    entry = next((item for item in entries if item["slug"] == slug), None)
    if not entry:
        raise HTTPException(status_code=404, detail="Journal not found.")
    article = (JOURNAL_ARTICLES / entry["article"]).read_text(encoding="utf-8")
    return {**entry, "content": article}


@app.get("/api/discover")
def discover(limit: int = 16) -> dict[str, list[dict[str, Any]]]:
    """Return poster-backed catalogue titles for the home display."""
    safe_limit = min(max(limit, 1), 12)
    catalogue = pd.read_csv(CATALOGUE_PATH)
    posters = _poster_lookup()
    recent = catalogue[catalogue["movie_id"].astype(int).isin(posters)].sort_values(
        ["year", "movie_id"], ascending=False
    ).head(safe_limit)
    return {"movies": [_movie_payload(row, posters) for row in recent.to_dict("records")]}


@app.post("/api/recommendations")
def personalised_recommendations(request: SessionRequest) -> dict[str, Any]:
    session_id, _ = _manager_for(request.session_id)
    try:
        movies = _home_recommendations(session_id)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Recommendation loading failed: {exc}") from exc
    return {"session_id": session_id, "recommendations": movies}


@app.post("/api/recommendations/next")
def next_recommendations(request: SessionRequest) -> dict[str, Any]:
    session_id, _ = _manager_for(request.session_id)
    return {"session_id": session_id, "recommendations": _home_recommendations(session_id, next_set=True)}


@app.post("/api/watched")
def mark_watched(request: WatchedRequest) -> dict[str, Any]:
    catalogue = load_catalogue()
    if not (catalogue["movie_id"].astype(int) == request.movie_id).any():
        raise HTTPException(status_code=404, detail="Movie not found.")
    watched = _watched_ids()
    watched.add(request.movie_id)
    _save_watched(watched)
    return {"movie_id": request.movie_id, "watched": True}


@app.post("/api/ratings")
def submit_rating(request: RatingRequest) -> dict[str, Any]:
    history = load_rating_history()
    if any(int(record["movie_id"]) == request.movie_id for record in history):
        raise HTTPException(status_code=409, detail="This movie has already been rated.")
    catalogue = load_catalogue()
    selected = catalogue[catalogue["movie_id"].astype(int) == request.movie_id]
    if selected.empty:
        raise HTTPException(status_code=404, detail="Movie not found.")
    watched = _watched_ids(); watched.add(request.movie_id); _save_watched(watched)
    profile = load_profile()
    update_from_rating(profile, selected.iloc[0], request.rating)
    history.append({"movie_id": request.movie_id, "rating": request.rating})
    save_profile(profile); save_rating_history(history)
    session_id, _ = _manager_for(request.session_id)
    return {"session_id": session_id, "recommendations": _home_recommendations(session_id, next_set=True)}


@app.post("/api/ratings/batch")
def submit_ratings_batch(request: BatchRatingRequest) -> dict[str, Any]:
    """Validate the complete batch before persisting any learner updates."""
    movie_ids = [item.movie_id for item in request.ratings]
    if len(movie_ids) != len(set(movie_ids)):
        raise HTTPException(status_code=400, detail="Each movie can be rated only once per batch.")
    history = load_rating_history()
    rated_ids = {int(record["movie_id"]) for record in history}
    duplicates = sorted(set(movie_ids).intersection(rated_ids))
    if duplicates:
        raise HTTPException(status_code=409, detail=f"Movies already rated: {duplicates}")
    watched = _watched_ids()
    missing_watched = sorted(set(movie_ids) - watched)
    if missing_watched:
        raise HTTPException(status_code=400, detail="Mark every rated movie as watched first.")
    catalogue = load_catalogue()
    selected = {}
    for movie_id in movie_ids:
        rows = catalogue[catalogue["movie_id"].astype(int) == movie_id]
        if rows.empty:
            raise HTTPException(status_code=404, detail=f"Movie not found: {movie_id}")
        selected[movie_id] = rows.iloc[0]
    profile = load_profile()
    for item in request.ratings:
        update_from_rating(profile, selected[item.movie_id], item.rating)
    updated_history = [*history, *[{"movie_id": item.movie_id, "rating": item.rating} for item in request.ratings]]
    save_profile(profile)
    save_rating_history(updated_history)
    session_id, _ = _manager_for(request.session_id)
    return {"session_id": session_id, "saved_movie_ids": movie_ids, "recommendations": _home_recommendations(session_id, next_set=True)}


@app.get("/api/movies/{movie_id}")
def movie_details(movie_id: int) -> dict[str, Any]:
    movie = load_catalogue()[lambda frame: frame["movie_id"].astype(int) == movie_id]
    if movie.empty:
        raise HTTPException(status_code=404, detail="Movie not found.")
    return _movie_payload(movie.iloc[0].to_dict(), _poster_lookup())


@app.post("/api/chat")
def chat(request: ChatRequest) -> dict[str, Any]:
    session_id, manager = _manager_for(request.session_id)
    try:
        result = manager.process_message(request.message)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        # Ollama connection/time-out failures are expected local setup issues.
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Unable to process this request.") from exc

    posters = _poster_lookup()
    movies = [_movie_payload(movie, posters) for movie in result.recommendations]
    if result.clarification_question:
        response_text = result.clarification_question
    elif movies:
        response_text = f"I found {len(movies)} films that fit your current taste."
    elif result.next_step == "search":
        response_text = "I couldn't find a close match. Try broadening one of the filters."
    else:
        response_text = "Tell me the mood, language, or kind of film you want to watch."

    manager.state.add_message("assistant", response_text)
    return {
        "session_id": session_id,
        "next_step": result.next_step,
        "message": response_text,
        "recommendations": movies,
        "active_intent": result.active_intent.model_dump(mode="json"),
    }
