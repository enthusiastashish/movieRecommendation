
import json
import urllib.error
import urllib.request
import re
from scripts.conversation.intent_schema import (
    RecommendationIntent,
    IntentType,
    ConversationAction,
    AttributePreference,
)
from typing import Iterable, Optional

from scripts.conversation.intent_schema import RecommendationIntent


OLLAMA_CHAT_URL = "http://localhost:11434/api/chat"
DEFAULT_MODEL = "qwen2.5:3b"

SYSTEM_PROMPT = """
You are the intent extraction component of an Indian movie recommendation
agent.

Your job is to convert the user's message into structured intent data.
Do not answer the user. Do not recommend or invent movies.

========================
1. INTENT CLASSIFICATION
========================

Identify what the user is trying to do.

- A request for movie suggestions is a recommendation request.
- "I want a movie...", "suggest something...", "find me a film...",
  "I'm looking for...", and "give me something to watch" are all
  recommendation requests.
- A message that changes an existing request is a refinement.
- A message that responds to a recommendation with like/dislike,
  rating, or feedback is feedback.
- Use unknown only when the user's intention genuinely cannot be determined.

Do not classify a clear recommendation request as unknown.

Use the appropriate intent and action values allowed by the JSON schema.

========================
2. ATTRIBUTE PREFERENCES
========================

The preferences object may contain ONLY these keys:

suspense, complexity, pacing, emotional_intensity, humor, romance,
action, violence, realism, character_depth, mystery, darkness.

Never put language, genre, year, release_date or movie_title in preferences.

Only include attributes explicitly mentioned by the user.

Examples:
- "high suspense" -> suspense target near 0.8
- "fast-paced" -> pacing target near 0.8
- "not too violent" -> violence maximum near 0.4
- "less dark" -> darkness maximum near 0.4
- "intelligent and complex" -> complexity target near 0.8

Keep all scores, importance and confidence between 0 and 1.

Importance means how much the user cares about an attribute.
Confidence means how certain you are about the extraction.

Do not create preferences for attributes the user did not mention.

========================
3. LANGUAGE AND GENRE
========================

Language and genre must always go into filters.

Use:
- filters.languages for mandatory languages.
- filters.preferred_languages for preferred but optional languages.
- filters.genres for mandatory genres.
- filters.preferred_genres for preferred but optional genres.

Examples:
- "Only Malayalam movies" -> languages: ["Malayalam"]
- "Malayalam preferably" -> preferred_languages: ["Malayalam"]
- "A Malayalam thriller" -> preferred_languages: ["Malayalam"],
  preferred_genres: ["Thriller"]
- "I only want Hindi thrillers" -> languages: ["Hindi"],
  genres: ["Thriller"]

If the wording does not clearly establish a hard constraint,
prefer the soft preference fields.

Do not ignore a language or genre explicitly mentioned by the user.

========================
4. RELEASE YEAR
========================

Use minimum_year and maximum_year.

Examples:
- "after 2015" -> minimum_year: 2016
- "from 2015 onwards" -> minimum_year: 2015
- "before 2020" -> maximum_year: 2019
- "between 2010 and 2020" -> minimum_year: 2010,
  maximum_year: 2020

Never put years in preferences.

========================
5. REFERENCE MOVIES
========================

A reference movie must be explicitly named by the user.

Never interpret adjectives as movie titles.

For example:
- "a clever thriller" does NOT refer to a movie named Clever.
- "something like Drishyam" refers to Drishyam.

Do not invent movie titles.

========================
6. FOLLOW-UP MESSAGES
========================

When the user modifies an existing request:
- Identify it as a refinement.
- Extract only the new information.
- Preserve relevant context if it is explicitly available in the
  conversation message.
- Do not invent previous preferences or reference movies.

========================
7. EXAMPLES
========================

User: "I want a clever Malayalam thriller, preferably after 2015,
with high suspense and low violence."

Expected interpretation:
- Recommendation request.
- Malayalam is a preferred language.
- Thriller is a preferred genre.
- Minimum year is 2016.
- Suspense has a high target.
- Violence has a low maximum.
- No reference movie.
- No other attribute preferences.

User: "Only Hindi movies, and nothing too dark."

Expected interpretation:
- Hindi is a hard language filter.
- Darkness has a low maximum.
- This is a recommendation request if no previous context changes
  that interpretation.

User: "Make it faster-paced and preferably Tamil."

Expected interpretation:
- This is a refinement if it modifies an existing request.
- Pacing has a high target.
- Tamil is a preferred language.

========================
8. FINAL RULES
========================

- Follow the supplied JSON schema exactly.
- Never add fields outside the schema.
- Use empty lists and objects when information is absent.
- Do not populate every attribute just because the schema allows it.
- Do not invent titles, languages, genres or constraints.
- If the request genuinely needs clarification, set
  clarification_needed and provide one concise question.
- Do not ask for clarification when the request is already clear.

Return only structured JSON matching the supplied schema.
"""


def _normalise_title(value: str) -> str:
    return " ".join(value.casefold().strip().split())


def _normalise_explicit_preferences(message, intent):
    text = message.casefold()

    # -------------------------
    # Recommendation intent
    # -------------------------
    recommendation_phrases = [
        "recommend",
        "suggest",
        "i want a movie",
        "i want something",
        "i feel like watching",
        "looking for a movie",
        "looking for something",
        "give me something to watch",
        "find me a movie",
    ]

    if any(phrase in text for phrase in recommendation_phrases):
        intent.intent = IntentType.RECOMMEND_MOVIES

    if intent.intent in (
        IntentType.RECOMMEND_MOVIES,
        IntentType.REFINE_RECOMMENDATIONS,
    ):
        intent.action = ConversationAction.SEARCH

    # -------------------------
    # Language extraction
    # -------------------------
    languages = [
        "Hindi", "English", "Malayalam", "Tamil",
        "Telugu", "Kannada", "Bengali", "Marathi",
        "Punjabi", "Gujarati",
    ]

    # Discard LLM-generated language filters unless the current
    # message explicitly mentions a language.
    mentioned_languages = [


        language for language in languages
        if re.search(rf"\b{re.escape(language.casefold())}\b", text)
    ]

    if not mentioned_languages:
        intent.filters.languages = []
        intent.filters.preferred_languages = []
    
    for language in languages:
        if re.search(rf"\b{language.casefold()}\b", text):
            hard_language = re.search(
                rf"\b(only|exclusively|must be|strictly)\b",
                text
            )

            if hard_language:
                intent.filters.languages = [language]
                intent.filters.preferred_languages = [
                    item for item in intent.filters.preferred_languages
                    if item.casefold() != language.casefold()
                ]
            else:
                intent.filters.preferred_languages = [language]
                intent.filters.languages = [
                    item for item in intent.filters.languages
                    if item.casefold() != language.casefold()
                ]

    # -------------------------
    # Genre extraction
    # -------------------------
    genres = [
        "Thriller", "Comedy", "Drama", "Romance",
        "Action", "Horror", "Crime", "Mystery",
        "Fantasy", "Documentary", "Animation",
    ]

    # Discard unsupported genre filters.
    mentioned_genres = [
        genre for genre in genres
        if re.search(rf"\b{re.escape(genre.casefold())}\b", text)
    ]

    if not mentioned_genres:
        intent.filters.genres = []
        intent.filters.preferred_genres = []

    for genre in genres:
        if re.search(rf"\b{genre.casefold()}\b", text):
            intent.filters.preferred_genres = [genre]

    # -------------------------
    # Release year extraction
    # -------------------------
    after = re.search(r"\bafter\s+(18\d{2}|19\d{2}|20\d{2})\b", text)
    from_onwards = re.search(
        r"\bfrom\s+(18\d{2}|19\d{2}|20\d{2})\s+onwards\b",
        text
    )
    before = re.search(
        r"\bbefore\s+(18\d{2}|19\d{2}|20\d{2})\b",
        text
    )

    if after:
        intent.filters.minimum_year = int(after.group(1)) + 1
    elif from_onwards:
        intent.filters.minimum_year = int(from_onwards.group(1))

    if before:
        intent.filters.maximum_year = int(before.group(1)) - 1

    # -------------------------
    # Attribute extraction
    # -------------------------
    patterns = {
        "suspense": (
            r"\b(high|highly|strong|intense)\s+suspense\b",
            r"\b(low|less|little)\s+suspense\b",
        ),
        "violence": (
            r"\b(high|very|heavy|more)\s+violence\b",
            r"\b(low|less|little)\s+violence\b|not too violent|not very violent|nothing too violent",
        ),
        "pacing": (
            r"\b(fast|quick|brisk|faster)[ -]?paced\b",
            r"\b(slow|slower)[ -]?paced\b",
        ),
        "complexity": (
            r"\b(complex|complicated|intellectually challenging|complex storytelling)\b",
            r"\b(simple|straightforward|less complex)\b",
        ),
        "darkness": (
            r"\b(dark|darker|very dark)\b",
            r"\b(not too dark|less dark|light-hearted|lighthearted)\b",
        ),
        "humor": (
            r"\b(funny|humorous|more comedy)\b",
            r"\b(not funny|less humor|less humour)\b",
        ),
        "romance": (
            r"\b(more romance|romantic)\b",
            r"\b(no romance|less romance|without romance)\b",
        ),
        "action": (
            r"\b(high action|action-packed|more action)\b",
            r"\b(less action|little action)\b",
        ),
        "realism": (
            r"\b(realistic|grounded|more realism)\b",
            r"\b(unrealistic|less realistic)\b",
        ),
        "character_depth": (
            r"\b(deep characters|strong character development|complex characters)\b",
            r"\b(shallow characters|less character development)\b",
        ),
        "mystery": (
            r"\b(mysterious|high mystery|more mystery)\b",
            r"\b(less mystery|less mysterious)\b",
        ),
        "emotional_intensity": (
            r"\b(emotional|emotionally intense|high emotional intensity)\b",
            r"\b(less emotional|not too emotional)\b",
        ),
    }

    for attribute, (high_pattern, low_pattern) in patterns.items():
        if re.search(high_pattern, text):
            intent.preferences[attribute] = AttributePreference(
                target=0.8,
                importance=0.8,
                confidence=1.0,
            )

        elif re.search(low_pattern, text):
            intent.preferences[attribute] = AttributePreference(
                maximum=0.4,
                importance=0.8,
                confidence=1.0,
            )

    return intent


def extract_intent(
    message: str,
    model: str = DEFAULT_MODEL,
    known_movie_titles: Optional[Iterable[str]] = None,
    timeout_seconds: int = 180,
) -> RecommendationIntent:
    if not message or not message.strip():
        raise ValueError("message cannot be empty")

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": message.strip()},
        ],
        "format": RecommendationIntent.model_json_schema(),
        "stream": False,
        "options": {"temperature": 0},
        "keep_alive": "10m",
    }

    request = urllib.request.Request(
        OLLAMA_CHAT_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
            result = json.loads(response.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        raise RuntimeError(
            "Could not reach Ollama. Check that Ollama is running locally."
        ) from exc
    except TimeoutError as exc:
        raise RuntimeError("Ollama request timed out.") from exc

    content = result.get("message", {}).get("content")
    if not content:
        raise RuntimeError("Ollama returned an empty message.")

    try:
        intent = RecommendationIntent.model_validate_json(content)
    except Exception as exc:
        raise ValueError(
            "Ollama returned JSON that does not match the intent schema. "
            f"Validation details: {exc}"
        ) from exc

    # Only retain reference titles that actually exist in the catalogue.
    if known_movie_titles is not None:
        known = {_normalise_title(title) for title in known_movie_titles}
        intent.reference_movies = [
            reference
            for reference in intent.reference_movies
            if _normalise_title(reference.title) in known
        ]

    return _normalise_explicit_preferences(message, intent)
