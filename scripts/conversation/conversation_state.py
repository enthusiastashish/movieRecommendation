from datetime import datetime, timezone
from typing import Dict, List, Optional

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
        self.current_intent = intent
        self.pending_question = intent.clarification_question
        self.updated_at = datetime.now(timezone.utc)

    def remember_recommendations(self, titles: List[str]) -> None:
        self.last_recommendation_titles = list(titles)
        self.updated_at = datetime.now(timezone.utc)

    def exclude_titles(self, titles: List[str]) -> None:
        existing = {title.casefold() for title in self.excluded_titles_this_session}
        for title in titles:
            if title.casefold() not in existing:
                self.excluded_titles_this_session.append(title)
                existing.add(title.casefold())
        self.updated_at = datetime.now(timezone.utc)

    def recent_messages(self, limit: int = 12) -> List[ConversationMessage]:
        if limit <= 0:
            return []
        return self.messages[-limit:]
