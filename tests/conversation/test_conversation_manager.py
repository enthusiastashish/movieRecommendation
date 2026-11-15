
import unittest
from unittest.mock import patch

from scripts.conversation.conversation_manager import ConversationManager
from scripts.conversation.intent_schema import (
    RecommendationIntent,
    IntentType,
    ConversationAction,
)


class TestConversationManager(unittest.TestCase):

    def setUp(self):
        self.manager = ConversationManager()

    @patch("scripts.conversation.conversation_manager.extract_intent")
    def test_multi_turn_context_preservation(self, mock_extract):

        mock_extract.side_effect = [
            RecommendationIntent(
                intent=IntentType.RECOMMEND_MOVIES,
                action=ConversationAction.SEARCH,
                filters={
                    "preferred_languages": ["Malayalam"],
                    "preferred_genres": ["Thriller"],
                },
                preferences={
                    "suspense": {"target": 0.8}
                },
            ),
            RecommendationIntent(
                intent=IntentType.UNKNOWN,
                preferences={
                    "pacing": {"target": 0.8}
                },
            ),
            RecommendationIntent(
                intent=IntentType.UNKNOWN,
                preferences={
                    "violence": {"maximum": 0.4}
                },
            ),
        ]

        self.manager.process_message(
            "I want a Malayalam thriller with high suspense."
        )

        self.manager.process_message(
            "Make it faster-paced."
        )

        result = self.manager.process_message(
            "And nothing too violent."
        )

        active = result.active_intent

        self.assertEqual(result.next_step, "search")
        self.assertEqual(
            active.intent,
            IntentType.REFINE_RECOMMENDATIONS,
        )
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
        self.assertIn("violence", active.preferences)

        self.assertEqual(
            active.preferences["violence"].maximum,
            0.4,
        )

        self.assertEqual(len(self.manager.state.messages), 3)

    def test_reset_creates_new_session(self):
        old_session_id = self.manager.state.session_id

        self.manager.state.add_message("user", "Hello")
        self.manager.reset()

        self.assertNotEqual(
            self.manager.state.session_id,
            old_session_id,
        )
        self.assertEqual(len(self.manager.state.messages), 0)


if __name__ == "__main__":
    unittest.main()
