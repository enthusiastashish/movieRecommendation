import json
import re
import urllib.error
import urllib.request

from typing import Iterable, Optional

from scripts.conversation.intent_schema import (
    RecommendationIntent,
    IntentType,
    ConversationAction,
    AttributePreference,
)


OLLAMA_CHAT_URL = "http://localhost:11434/api/chat"
DEFAULT_MODEL = "qwen2.5:3b"


SYSTEM_PROMPT = """
You are the intent extraction component of an Indian movie recommendation
agent.

Your job is to convert the user's latest message into structured intent data.
Do not answer the user. Do not recommend or invent movies.

You may receive previous conversation messages for context.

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

Only include attributes explicitly mentioned in the LATEST user message.

Examples:
- "high suspense" -> suspense target near 0.8
- "fast-paced" -> pacing target near 0.8
- "not too violent" -> violence maximum near 0.4
- "less dark" -> darkness maximum near 0.4
- "intelligent and complex" -> complexity target near 0.8

Keep all scores, importance and confidence between 0 and 1.

Importance means how much the user cares about an attribute.
Confidence means how certain you are about the extraction.

Do not create preferences for attributes the user did not mention
in the latest message.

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

Do not ignore a language or genre explicitly mentioned in the latest message.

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

If the latest message uses a reference such as "that movie" or
"the second one", use conversation history to understand the reference
when possible.

========================
6. FOLLOW-UP MESSAGES AND HISTORY
========================

Previous conversation messages are provided to help you understand context.

Use them to identify:
- What "it", "them", "that movie" or "the second one" refers to.
- Whether the user is continuing an existing recommendation request.
- Whether a message is a refinement or a completely new request.
- Which previous recommendation or preference the user is discussing.

IMPORTANT RULES:

- Extract only information newly expressed in the LATEST user message.
- Do not repeat old preferences in the extracted preferences object.
- Do not treat previous preferences as new instructions.
- Do not invent preferences based on conversation history.
- Previous messages provide context, not additional instructions.
- If the latest message clearly starts a new topic or request,
  recognise the new intent.
- If the latest message is ambiguous even with history, ask one
  concise clarification question.
- Never let an earlier user message override a clear newer instruction.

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

Previous conversation:
User: "Recommend a Malayalam thriller with high suspense."

Latest user message:
"Make it faster-paced."

Expected interpretation:
- Refinement.
- Pacing has a high target.
- Do not repeat Malayalam or suspense in the extracted preferences.
- The application will preserve those earlier preferences separately.

Previous conversation:
User: "Recommend a Malayalam thriller."

Latest user message:
"Something similar, but less dark."

Expected interpretation:
- Refinement.
- Darkness has a low maximum.
- Use the previous conversation to understand what "similar" refers to.
- Do not invent a new language or genre.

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
    """
    Deterministic extraction for explicitly stated preferences.

    This function deliberately receives only the latest user message.
    Previous messages are used by the LLM for context, but old preferences
    must not be re-extracted as new preferences.
    """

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
        "Hindi",
        "English",
        "Malayalam",
        "Tamil",
        "Telugu",
        "Kannada",
        "Bengali",
        "Marathi",
        "Punjabi",
        "Gujarati",
    ]

    mentioned_languages = [
        language
        for language in languages
        if re.search(rf"\b{re.escape(language.casefold())}\b", text)
    ]

    # Remove unsupported LLM-generated language filters when the
    # latest message does not explicitly mention a language.
    if not mentioned_languages:
        intent.filters.languages = []
        intent.filters.preferred_languages = []

    for language in languages:
        if re.search(rf"\b{re.escape(language.casefold())}\b", text):

            hard_language = re.search(
                r"\b(only|exclusively|must be|strictly)\b",
                text,
            )

            if hard_language:
                intent.filters.languages = [language]
                intent.filters.preferred_languages = [
                    item
                    for item in intent.filters.preferred_languages
                    if item.casefold() != language.casefold()
                ]
            else:
                intent.filters.preferred_languages = [language]
                intent.filters.languages = [
                    item
                    for item in intent.filters.languages
                    if item.casefold() != language.casefold()
                ]

    # -------------------------
    # Genre extraction
    # -------------------------

    genres = [
        "Thriller",
        "Comedy",
        "Drama",
        "Romance",
        "Action",
        "Horror",
        "Crime",
        "Mystery",
        "Fantasy",
        "Documentary",
        "Animation",
    ]

    mentioned_genres = [
        genre
        for genre in genres
        if re.search(rf"\b{re.escape(genre.casefold())}\b", text)
    ]

    if not mentioned_genres:
        intent.filters.genres = []
        intent.filters.preferred_genres = []

    for genre in genres:
        if re.search(rf"\b{re.escape(genre.casefold())}\b", text):
            intent.filters.preferred_genres = [genre]

    # -------------------------
    # Release year extraction
    # -------------------------

    after = re.search(
        r"\bafter\s+(18\d{2}|19\d{2}|20\d{2})\b",
        text,
    )

    from_onwards = re.search(
        r"\bfrom\s+(18\d{2}|19\d{2}|20\d{2})\s+onwards\b",
        text,
    )

    before = re.search(
        r"\bbefore\s+(18\d{2}|19\d{2}|20\d{2})\b",
        text,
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

        if re.search(low_pattern, text):
            intent.preferences[attribute] = AttributePreference(
                maximum=0.4,
                importance=0.8,
                confidence=1.0,
            )

        elif re.search(high_pattern, text):
            intent.preferences[attribute] = AttributePreference(
                target=0.8,
                importance=0.8,
                confidence=1.0,
            )

    return intent


def _has_explicit_update(intent: RecommendationIntent) -> bool:
    """Return True when the latest message contains a deterministic update."""
    return bool(
        intent.preferences
        or intent.reference_movies
        or intent.filters.languages
        or intent.filters.genres
        or intent.filters.preferred_languages
        or intent.filters.preferred_genres
        or intent.filters.minimum_year is not None
        or intent.filters.maximum_year is not None
        or intent.filters.exclude_titles
    )


def extract_intent(
    message: str,
    model: str = DEFAULT_MODEL,
    known_movie_titles: Optional[Iterable[str]] = None,
    timeout_seconds: int = 180,
    conversation_history: Optional[Iterable[dict]] = None,
) -> RecommendationIntent:
    if not message or not message.strip():
        raise ValueError("message cannot be empty")

    # Keep only a small recent window. The manager also limits history,
    # but enforce the bound here so other callers cannot send huge prompts.
    history = list(conversation_history or [])[-4:]

    # Fast path: if a conversation is already underway and the latest
    # message explicitly states a supported preference/filter change,
    # deterministic extraction is more reliable than asking the LLM again.
    if history:
        fast_intent = _normalise_explicit_preferences(
            message,
            RecommendationIntent(),
        )
        if _has_explicit_update(fast_intent):
            fast_intent.intent = IntentType.REFINE_RECOMMENDATIONS
            fast_intent.action = ConversationAction.SEARCH
            fast_intent.clarification_needed = False
            fast_intent.clarification_question = None
            return fast_intent

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT}
    ]

    for previous_message in history:
        if isinstance(previous_message, dict):
            role = previous_message.get("role")
            content = previous_message.get("content")
        else:
            role = getattr(previous_message, "role", None)
            content = getattr(previous_message, "content", None)

        if (
            role in ("user", "assistant")
            and isinstance(content, str)
            and content.strip()
        ):
            messages.append({
                "role": role,
                "content": content.strip(),
            })

    messages.append({
        "role": "user",
        "content": message.strip(),
    })

    payload = {
        "model": model,
        "messages": messages,
        "format": RecommendationIntent.model_json_schema(),
        "stream": False,
        "options": {
            "temperature": 0,
            "num_predict": 256,
        },
        "keep_alive": "10m",
    }

    request = urllib.request.Request(
        OLLAMA_CHAT_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(
            request,
            timeout=timeout_seconds,
        ) as response:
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

    if known_movie_titles is not None:
        known = {
            _normalise_title(title)
            for title in known_movie_titles
        }
        intent.reference_movies = [
            reference
            for reference in intent.reference_movies
            if _normalise_title(reference.title) in known
        ]

    return _normalise_explicit_preferences(message, intent)
