from enum import Enum
from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field, model_validator


class IntentType(str, Enum):
    RECOMMEND_MOVIES = "recommend_movies"
    REFINE_RECOMMENDATIONS = "refine_recommendations"
    EXPLAIN_RECOMMENDATION = "explain_recommendation"
    RATE_MOVIE = "rate_movie"
    UPDATE_PREFERENCES = "update_preferences"
    GENERAL_MOVIE_QUESTION = "general_movie_question"
    UNKNOWN = "unknown"


class ConversationAction(str, Enum):
    SEARCH = "search"
    ASK_CLARIFICATION = "ask_clarification"
    EXPLAIN = "explain"
    RECORD_FEEDBACK = "record_feedback"
    ANSWER = "answer"
    NONE = "none"


MovieAttribute = Literal[
    "suspense",
    "complexity",
    "pacing",
    "emotional_intensity",
    "humor",
    "romance",
    "action",
    "violence",
    "realism",
    "character_depth",
    "mystery",
    "darkness",
]


class AttributePreference(BaseModel):
    target: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    minimum: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    maximum: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    importance: float = Field(default=0.5, ge=0.0, le=1.0)
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def validate_bounds(self):
        if self.minimum is not None and self.maximum is not None:
            if self.minimum > self.maximum:
                raise ValueError("minimum cannot exceed maximum")
        if self.target is not None and (
            (self.minimum is not None and self.target < self.minimum)
            or (self.maximum is not None and self.target > self.maximum)
        ):
            raise ValueError("target must fall within the specified bounds")
        return self


class MovieReference(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    year: Optional[int] = Field(default=None, ge=1888, le=2100)
    language: Optional[str] = Field(default=None, max_length=50)
    role: str = Field(default="similarity_reference")


class MovieFilters(BaseModel):
    # Hard constraints: recommendations must satisfy these.
    languages: List[str] = Field(default_factory=list)
    genres: List[str] = Field(default_factory=list)
    minimum_year: Optional[int] = Field(default=None, ge=1888, le=2100)
    maximum_year: Optional[int] = Field(default=None, ge=1888, le=2100)

    # Soft preferences: use for ranking, not exclusion.
    preferred_languages: List[str] = Field(default_factory=list)
    preferred_genres: List[str] = Field(default_factory=list)

    exclude_titles: List[str] = Field(default_factory=list)
    include_watched: bool = False

    @model_validator(mode="after")
    def validate_year_range(self):
        if (
            self.minimum_year is not None
            and self.maximum_year is not None
            and self.minimum_year > self.maximum_year
        ):
            raise ValueError("minimum_year cannot exceed maximum_year")
        return self


class RecommendationIntent(BaseModel):
    intent: IntentType = IntentType.UNKNOWN
    action: ConversationAction = ConversationAction.NONE
    reference_movies: List[MovieReference] = Field(default_factory=list)

    # Keys are restricted to the 12 known movie attributes.
    # Language, genre and year belong in filters, never here.
    preferences: Dict[MovieAttribute, AttributePreference] = Field(
        default_factory=dict
    )

    filters: MovieFilters = Field(default_factory=MovieFilters)
    clarification_needed: bool = False
    clarification_question: Optional[str] = None
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    user_feedback: Optional[str] = None

    @model_validator(mode="after")
    def validate_clarification(self):
        if self.clarification_needed and not self.clarification_question:
            raise ValueError(
                "clarification_question is required when clarification_needed is true"
            )
        return self
