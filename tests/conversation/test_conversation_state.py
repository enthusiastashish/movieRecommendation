
import unittest

from scripts.conversation.conversation_state import ConversationState
from scripts.conversation.intent_schema import (
    RecommendationIntent,
    IntentType,
)


class TestConversationState(unittest.TestCase):

    def setUp(self):
        self.state = ConversationState(session_id="test-session")

    def test_preserves_previous_preferences(self):
        first = RecommendationIntent(
            intent=IntentType.RECOMMEND_MOVIES,
            filters={
                "preferred_languages": ["Malayalam"],
                "preferred_genres": ["Thriller"],
            },
            preferences={
                "suspense": {"target": 0.8}
            },
        )

        second = RecommendationIntent(
            intent=IntentType.REFINE_RECOMMENDATIONS,
            preferences={
                "pacing": {"target": 0.8}
            },
        )

        self.state.merge_intent(first)
        self.state.merge_intent(second)

        active = self.state.current_intent

        self.assertIn(
            "Malayalam",
            active.filters.preferred_languages,
        )
        self.assertIn(
            "Thriller",
            active.filters.preferred_genres,
        )
        self.assertIn("suspense", active.preferences)
        self.assertIn("pacing", active.preferences)

    def test_new_attribute_does_not_remove_old_attribute(self):
        self.state.merge_intent(
            RecommendationIntent(
                preferences={"suspense": {"target": 0.8}}
            )
        )

        self.state.merge_intent(
            RecommendationIntent(
                preferences={"pacing": {"target": 0.8}}
            )
        )

        self.assertEqual(
            len(self.state.current_intent.preferences),
            2,
        )

    def test_excluded_titles_are_unique(self):
        self.state.exclude_titles(["Movie A", "Movie B"])
        self.state.exclude_titles(["movie a", "Movie C"])

        self.assertEqual(
            len(self.state.excluded_titles_this_session),
            3,
        )

    def test_remember_recommendations(self):
        self.state.remember_recommendations(
            ["Movie A", "Movie B"]
        )

        self.assertEqual(
            self.state.last_recommendation_titles,
            ["Movie A", "Movie B"],
        )


if __name__ == "__main__":
    unittest.main()
