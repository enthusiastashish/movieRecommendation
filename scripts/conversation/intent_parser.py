import re
from typing import Optional

from scripts.conversation.intent_schema import (
    AttributePreference,
    ConversationAction,
    IntentType,
    MovieFilters,
    MovieReference,
    RecommendationIntent,
)
from scripts.conversation.conversation_state import ConversationState


# Transparent starter mappings. These are product heuristics, not learned values.
# We will calibrate them with test conversations before connecting an LLM.
ATTRIBUTE_PHRASES = {
    "pacing": {
        "very fast": (0.95, 0.9),
        "fast-paced": (0.85, 0.8),
        "faster": (0.80, 0.7),
        "slow-paced": (0.25, 0.7),
        "slower": (0.30, 0.6),
    },
    "darkness": {
        "not too dark": (None, 0.45),
        "less dark": (None, 0.40),
        "darker": (0.80, None),
        "light-hearted": (None, 0.35),
    },
    "violence": {
        "less violent": (None, 0.35),
        "not too violent": (None, 0.40),
        "no violence": (None, 0.10),
        "violent": (0.75, None),
    },
    "suspense": {
        "suspenseful": (0.80, None),
        "more suspense": (0.85, None),
        "less suspense": (0.25, None),
    },
    "complexity": {
        "intelligent": (0.80, None),
        "complex": (0.80, None),
        "mind-bending": (0.90, None),
        "simple": (0.25, None),
    },
}

LANGUAGE_ALIASES = {
    "hindi": "Hindi",
    "tamil": "Tamil",
    "telugu": "Telugu",
    "malayalam": "Malayalam",
    "kannada": "Kannada",
    "bengali": "Bengali",
    "marathi": "Marathi",
    "punjabi": "Punjabi",
    "english": "English",
}


def _merge_intent(
    current: RecommendationIntent,
    patch: RecommendationIntent,
) -> RecommendationIntent:
    """Apply only information present in the new message; retain prior context."""
    data = current.model_dump()

    if patch.intent != IntentType.UNKNOWN:
        data["intent"] = patch.intent
    if patch.action != ConversationAction.NONE:
        data["action"] = patch.action

    if patch.reference_movies:
        existing = {
            (item["title"].casefold(), item.get("year"))
            for item in data["reference_movies"]
        }
        for reference in patch.model_dump()["reference_movies"]:
            key = (reference["title"].casefold(), reference.get("year"))
            if key not in existing:
                data["reference_movies"].append(reference)
                existing.add(key)

    for attribute, preference in patch.model_dump()["preferences"].items():
        data["preferences"][attribute] = preference

    filters = patch.model_dump()["filters"]
    if filters["languages"]:
        data["filters"]["languages"] = filters["languages"]
    if filters["genres"]:
        data["filters"]["genres"] = filters["genres"]
    if filters["exclude_titles"]:
        existing_exclusions = {
            title.casefold() for title in data["filters"]["exclude_titles"]
        }
        for title in filters["exclude_titles"]:
            if title.casefold() not in existing_exclusions:
                data["filters"]["exclude_titles"].append(title)
                existing_exclusions.add(title.casefold())
    if filters["include_watched"]:
        data["filters"]["include_watched"] = True
    if filters["minimum_year"] is not None:
        data["filters"]["minimum_year"] = filters["minimum_year"]
    if filters["maximum_year"] is not None:
        data["filters"]["maximum_year"] = filters["maximum_year"]

    data["clarification_needed"] = patch.clarification_needed
    data["clarification_question"] = patch.clarification_question
    data["confidence"] = patch.confidence
    if patch.user_feedback is not None:
        data["user_feedback"] = patch.user_feedback

    return RecommendationIntent.model_validate(data)


def parse_message(
    message: str,
    state: Optional[ConversationState] = None,
) -> RecommendationIntent:
    """
    Parse a small, explicit set of common movie-request phrases.

    This is a deterministic baseline, not the final conversational model.
    It deliberately avoids guessing when it cannot recognise a preference.
    """
    if not message or not message.strip():
        raise ValueError("message cannot be empty")

    text = message.strip()
    lowered = text.casefold()

    patch = RecommendationIntent()
    recognised = False

    if any(term in lowered for term in (
        "recommend", "suggest", "what should i watch", "find me", "show me"
    )):
        patch.intent = IntentType.RECOMMEND_MOVIES
        patch.action = ConversationAction.SEARCH
        recognised = True
    elif any(term in lowered for term in (
        "more like", "something more", "less", "instead", "another one",
        "different", "refine"
    )):
        patch.intent = IntentType.REFINE_RECOMMENDATIONS
        patch.action = ConversationAction.SEARCH
        recognised = True
    elif any(term in lowered for term in (
        "why this", "why was", "explain this", "tell me why"
    )):
        patch.intent = IntentType.EXPLAIN_RECOMMENDATION
        patch.action = ConversationAction.EXPLAIN
        recognised = True
    elif any(term in lowered for term in (
        "i liked", "i loved", "i hated", "i disliked", "i watched"
    )):
        patch.intent = IntentType.RATE_MOVIE
        patch.action = ConversationAction.RECORD_FEEDBACK
        patch.user_feedback = text
        recognised = True

    # Language filters. "Hindi preferably" is treated as a language preference;
    # "Hindi only" is also a filter in this first version.
    languages = [
        canonical
        for alias, canonical in LANGUAGE_ALIASES.items()
        if re.search(rf"\b{re.escape(alias)}\b", lowered)
    ]
    if languages:
        patch.filters.languages = languages
        recognised = True

    # Attribute phrase mappings. The parser uses the first matching phrase
    # per attribute, with longer phrases checked first.
    for attribute, phrase_map in ATTRIBUTE_PHRASES.items():
        for phrase in sorted(phrase_map, key=len, reverse=True):
            if phrase in lowered:
                target, bound = phrase_map[phrase]
                values = {"importance": 0.7, "confidence": 0.65}
                if target is not None:
                    values["target"] = target
                if phrase in ("not too dark", "less dark", "light-hearted"):
                    values["maximum"] = bound
                elif phrase in (
                    "less violent", "not too violent", "no violence"
                ):
                    values["maximum"] = bound
                elif phrase == "darker":
                    values["minimum"] = bound
                elif attribute == "pacing" and target is not None:
                    values["target"] = target
                elif target is not None:
                    values["target"] = target
                patch.preferences[attribute] = AttributePreference(**values)
                recognised = True
                break

    # Basic reference-title extraction: capture text after "like" or
    # "similar to" until a contrast or punctuation. Catalogue resolution
    # (canonical title/year/language) is a later tool responsibility.
    reference_match = re.search(
        r"\b(?:like|similar to)\s+([A-Z][A-Za-z0-9:' -]{1,70})",
        text,
    )
    if reference_match:
        title = re.split(
            r"\b(?:but|however|except|with|without|and preferably)\b|[,;.!?]",
            reference_match.group(1),
            maxsplit=1,
            flags=re.IGNORECASE,
        )[0].strip()
        if title:
            patch.reference_movies.append(
                MovieReference(title=title, role="similarity_reference")
            )
            recognised = True

    # "I've watched those already" refers to the most recent recommendation set.
    if state and any(phrase in lowered for phrase in (
        "watched those already",
        "seen those already",
        "already watched them",
        "seen them already",
    )):
        patch.intent = IntentType.REFINE_RECOMMENDATIONS
        patch.action = ConversationAction.SEARCH
        patch.filters.exclude_titles = list(state.last_recommendation_titles)
        recognised = True

    if not recognised:
        patch.intent = IntentType.UNKNOWN
        patch.action = ConversationAction.ASK_CLARIFICATION
        patch.clarification_needed = True
        patch.clarification_question = (
            "Are you looking for movie recommendations, refining a previous list, "
            "or sharing feedback about a movie?"
        )
        patch.confidence = 0.25
    else:
        patch.confidence = 0.65

    if state is None:
        return patch

    merged = _merge_intent(state.current_intent, patch)
    state.add_message("user", text)
    state.set_intent(merged)
    if patch.filters.exclude_titles:
        state.exclude_titles(patch.filters.exclude_titles)
    return merged
