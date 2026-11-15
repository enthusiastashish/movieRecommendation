
import unittest

from scripts.conversation.intent_schema import (
    RecommendationIntent,
    IntentType,
)
from scripts.conversation.llm_intent_parser import (
    _normalise_explicit_preferences,
)


class TestIntentParser(unittest.TestCase):

    def test_explicit_language_and_genre(self):
        intent = RecommendationIntent()

        result = _normalise_explicit_preferences(
            "I want a Malayalam thriller.",
            intent,
        )

        self.assertIn(
            "Malayalam",
            result.filters.preferred_languages,
        )
        self.assertIn(
            "Thriller",
            result.filters.preferred_genres,
        )

    def test_year_extraction(self):
        intent = RecommendationIntent()

        result = _normalise_explicit_preferences(
            "Recommend something released after 2015.",
            intent,
        )

        self.assertEqual(result.filters.minimum_year, 2016)

    def test_high_suspense(self):
        intent = RecommendationIntent()

        result = _normalise_explicit_preferences(
            "I want high suspense.",
            intent,
        )

        self.assertEqual(
            result.preferences["suspense"].target,
            0.8,
        )

    def test_low_violence(self):
        intent = RecommendationIntent()

        result = _normalise_explicit_preferences(
            "Nothing too violent.",
            intent,
        )

        self.assertEqual(
            result.preferences["violence"].maximum,
            0.4,
        )

    def test_clever_does_not_force_complexity(self):
        intent = RecommendationIntent()

        result = _normalise_explicit_preferences(
            "I want something clever.",
            intent,
        )

        self.assertNotIn("complexity", result.preferences)

    def test_no_unmentioned_language(self):
        intent = RecommendationIntent(
            filters={
                "languages": ["Hindi"],
                "preferred_languages": ["Hindi"],
            }
        )

        result = _normalise_explicit_preferences(
            "Make it faster-paced.",
            intent,
        )

        self.assertEqual(result.filters.languages, [])
        self.assertEqual(result.filters.preferred_languages, [])


if __name__ == "__main__":
    unittest.main()
