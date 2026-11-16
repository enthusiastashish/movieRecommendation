"""HTTP adapter for the existing CinemaLens recommendation pipeline."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any
from uuid import uuid4

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from scripts.conversation.conversation_manager import ConversationManager


ROOT = Path(__file__).resolve().parent.parent
CATALOGUE_PATH = ROOT / "data" / "processed" / "recommendation_catalogue.csv"
POSTERS_PATH = ROOT / "data" / "processed" / "movie_posters.csv"

app = FastAPI(title="CinemaLens API", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

sessions: dict[str, ConversationManager] = {}


class ChatRequest(BaseModel):
    session_id: str | None = Field(default=None, max_length=128)
    message: str = Field(min_length=1, max_length=1000)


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


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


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
