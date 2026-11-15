
from typing import Iterable, Literal, Optional
from uuid import uuid4

from pydantic import BaseModel

from scripts.conversation.intent_schema import (
    RecommendationIntent,
    IntentType,
    ConversationAction,
)
from scripts.conversation.conversation_state import ConversationState
from scripts.conversation.llm_intent_parser import (
    extract_intent,
    DEFAULT_MODEL,
)


NextStep = Literal[
    "search",
    "clarify",
    "explain",
    "record_feedback",
    "answer",
    "none",
]


class ConversationTurnResult(BaseModel):
    session_id: str
    next_step: NextStep
    extracted_intent: RecommendationIntent
    active_intent: RecommendationIntent
    clarification_question: Optional[str] = None


class ConversationManager:
    """
    Coordinates intent extraction and temporary conversation state.

    It does not execute recommendation searches or modify long-term
    user taste profiles.
    """

    REFINEMENT_CUES = (
        "make it",
        "make them",
        "a bit more",
        "a little more",
        "more ",
        "less ",
        "faster",
        "slower",
        "instead",
        "also ",
        "and ",
        "but ",
        "not too",
        "nothing too",
        "without ",
        "preferably ",
    )

    def __init__(
        self,
        state: Optional[ConversationState] = None,
        model: str = DEFAULT_MODEL,
        known_movie_titles: Optional[Iterable[str]] = None,
    ):
        self.state = state or ConversationState(
            session_id=str(uuid4())
        )
        self.model = model
        self.known_movie_titles = (
            list(known_movie_titles)
            if known_movie_titles is not None
            else None
        )

    def _looks_like_refinement(self, message: str) -> bool:
        text = message.casefold().strip()
        return any(cue in text for cue in self.REFINEMENT_CUES)

    def _determine_next_step(
        self,
        intent: RecommendationIntent,
    ) -> NextStep:

        if intent.clarification_needed:
            return "clarify"

        if intent.intent in (
            IntentType.RECOMMEND_MOVIES,
            IntentType.REFINE_RECOMMENDATIONS,
        ):
            return "search"

        if intent.intent == IntentType.EXPLAIN_RECOMMENDATION:
            return "explain"

        if intent.intent in (
            IntentType.RATE_MOVIE,
            IntentType.UPDATE_PREFERENCES,
        ):
            return "record_feedback"

        if intent.intent == IntentType.GENERAL_MOVIE_QUESTION:
            return "answer"

        return "none"

    def process_message(self, message: str) -> ConversationTurnResult:
        """
        Process one user message and update the active session.

        The recommendation engine is not called here.
        """

        if not message or not message.strip():
            raise ValueError("message cannot be empty")

        # Record the original user message.
        self.state.add_message("user", message.strip())

        # Extract structured intent using the local LLM.
        new_intent = extract_intent(
            message=message,
            model=self.model,
            known_movie_titles=self.known_movie_titles,
        )

        # Detect likely follow-ups when an active recommendation
        # session already exists.
        has_active_search = self.state.current_intent.intent in (
            IntentType.RECOMMEND_MOVIES,
            IntentType.REFINE_RECOMMENDATIONS,
        )

        if (
            has_active_search
            and self._looks_like_refinement(message)
            and not new_intent.clarification_needed
        ):
            new_intent.intent = IntentType.REFINE_RECOMMENDATIONS
            new_intent.action = ConversationAction.SEARCH

        # Update the session without discarding previous preferences.
        self.state.merge_intent(new_intent)

        # Determine what the application should do next.
        next_step = self._determine_next_step(
            self.state.current_intent
        )

        return ConversationTurnResult(
            session_id=self.state.session_id,
            next_step=next_step,
            extracted_intent=new_intent,
            active_intent=self.state.current_intent,
            clarification_question=self.state.pending_question,
        )

    def reset(self) -> None:
        """Start a completely new conversation session."""
        self.state = ConversationState(
            session_id=str(uuid4())
        )
