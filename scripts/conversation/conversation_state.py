
from datetime import datetime, timezone
from typing import List, Optional

from pydantic import BaseModel, Field

from scripts.conversation.intent_schema import RecommendationIntent


class ConversationMessage(BaseModel):
    role: str
    content: str = Field(min_length=1)
    timestamp: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )


class ConversationState(BaseModel):
    """
    Temporary state for one conversation.

    This is deliberately separate from user_profile.json and rating_history.json.
    It stores current-session context; it does not silently change long-term taste.
    """

    session_id: str
    messages: List[ConversationMessage] = Field(default_factory=list)
    current_intent: RecommendationIntent = Field(
        default_factory=RecommendationIntent
    )
    last_recommendation_titles: List[str] = Field(default_factory=list)
    excluded_titles_this_session: List[str] = Field(default_factory=list)
    pending_question: Optional[str] = None
    updated_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    def add_message(self, role: str, content: str) -> None:
        self.messages.append(
            ConversationMessage(role=role, content=content)
        )
        self.updated_at = datetime.now(timezone.utc)

    def set_intent(self, intent: RecommendationIntent) -> None:
        """Replace the active intent completely."""
        self.current_intent = intent
        self.pending_question = intent.clarification_question
        self.updated_at = datetime.now(timezone.utc)

    def merge_intent(self, new_intent: RecommendationIntent) -> None:
        """
        Merge newly extracted information into the existing session intent.

        New non-empty values replace previous values for the same filter
        category. Unmentioned categories are preserved.
        """

        current = self.current_intent.model_copy(deep=True)

        # Update the overall intent when the new message provides one.
        if new_intent.intent.value != "unknown":
            current.intent = new_intent.intent

        if new_intent.action.value != "none":
            current.action = new_intent.action

        # Retain existing references unless new ones are supplied.
        if new_intent.reference_movies:
            current.reference_movies = new_intent.reference_movies

        # Update only attributes mentioned in the new message.
        current.preferences.update(new_intent.preferences)

        # Hard language and genre filters.
        if new_intent.filters.languages:
            current.filters.languages = new_intent.filters.languages

        if new_intent.filters.genres:
            current.filters.genres = new_intent.filters.genres

        # Soft language and genre preferences.
        if new_intent.filters.preferred_languages:
            current.filters.preferred_languages = (
                new_intent.filters.preferred_languages
            )

        if new_intent.filters.preferred_genres:
            current.filters.preferred_genres = (
                new_intent.filters.preferred_genres
            )

        # New year bounds replace old bounds only when explicitly supplied.
        if new_intent.filters.minimum_year is not None:
            current.filters.minimum_year = new_intent.filters.minimum_year

        if new_intent.filters.maximum_year is not None:
            current.filters.maximum_year = new_intent.filters.maximum_year

        # Accumulate excluded titles without duplicates.
        existing_exclusions = {
            title.casefold() for title in current.filters.exclude_titles
        }

        for title in new_intent.filters.exclude_titles:
            if title.casefold() not in existing_exclusions:
                current.filters.exclude_titles.append(title)
                existing_exclusions.add(title.casefold())

        current.filters.include_watched = (
            current.filters.include_watched
            or new_intent.filters.include_watched
        )

        current.clarification_needed = new_intent.clarification_needed
        current.clarification_question = new_intent.clarification_question

        if new_intent.confidence > 0:
            current.confidence = new_intent.confidence

        if new_intent.user_feedback is not None:
            current.user_feedback = new_intent.user_feedback

        self.current_intent = current
        self.pending_question = current.clarification_question
        self.updated_at = datetime.now(timezone.utc)

    def remember_recommendations(self, titles: List[str]) -> None:
        self.last_recommendation_titles = list(titles)
        self.updated_at = datetime.now(timezone.utc)

    def exclude_titles(self, titles: List[str]) -> None:
        existing = {
            title.casefold()
            for title in self.excluded_titles_this_session
        }

        for title in titles:
            if title.casefold() not in existing:
                self.excluded_titles_this_session.append(title)
                existing.add(title.casefold())

        self.updated_at = datetime.now(timezone.utc)

    def recent_messages(self, limit: int = 12) -> List[ConversationMessage]:
        if limit <= 0:
            return []
        return self.messages[-limit:]
