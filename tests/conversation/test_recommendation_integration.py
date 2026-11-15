
import unittest
from unittest.mock import patch, Mock

import pandas as pd

from scripts.conversation.conversation_manager import ConversationManager
from scripts.conversation.intent_schema import (
    RecommendationIntent,
    IntentType,
    ConversationAction,
)


class TestRecommendationIntegration(unittest.TestCase):

    def make_intent(
        self,
        intent_type=IntentType.RECOMMEND_MOVIES,
        preferences=None,
        clarification_needed=False,
        clarification_question=None,
    ):
        return RecommendationIntent(
            intent=intent_type,
            action=ConversationAction.SEARCH,
            preferences=preferences or {},
            clarification_needed=clarification_needed,
            clarification_question=clarification_question,
        )

    def make_results(self, titles):
        return pd.DataFrame([
            {
                "title": title,
                "year": 2024,
                "language": "Malayalam",
                "recommendation_score": 0.85,
            }
            for title in titles
        ])

    @patch("scripts.conversation.conversation_manager.extract_intent")
    def test_recommendation_request_calls_service(self, mock_extract):

        mock_extract.return_value = self.make_intent()

        recommendation_service = Mock(
            return_value=self.make_results(
                ["Joji", "Drishyam 2"]
            )
        )

        manager = ConversationManager(
            recommendation_function=recommendation_service
        )

        result = manager.process_message(
            "Recommend a Malayalam thriller."
        )

        self.assertEqual(result.next_step, "search")
        self.assertEqual(len(result.recommendations), 2)

        recommendation_service.assert_called_once()

        self.assertEqual(
            [movie["title"] for movie in result.recommendations],
            ["Joji", "Drishyam 2"],
        )

    @patch("scripts.conversation.conversation_manager.extract_intent")
    def test_refinement_preserves_context_and_excludes_previous(
        self, mock_extract
    ):

        mock_extract.side_effect = [
            self.make_intent(
                preferences={
                    "suspense": {"target": 0.8}
                }
            ),
            self.make_intent(
                intent_type=IntentType.REFINE_RECOMMENDATIONS,
                preferences={
                    "pacing": {"target": 0.8}
                }
            ),
        ]

        recommendation_service = Mock(
            side_effect=[
                self.make_results(["Joji", "Drishyam 2"]),
                self.make_results(["Manjummel Boys"]),
            ]
        )

        manager = ConversationManager(
            recommendation_function=recommendation_service
        )

        first = manager.process_message(
            "Recommend a Malayalam thriller."
        )

        second = manager.process_message(
            "Make it faster-paced."
        )

        # The original suspense preference must remain.
        self.assertIn(
            "suspense",
            second.active_intent.preferences,
        )

        # The new pacing preference must be added.
        self.assertIn(
            "pacing",
            second.active_intent.preferences,
        )

        # The first result must be excluded from the second search.
        second_call = recommendation_service.call_args_list[1]

        self.assertEqual(
            second_call.kwargs["previously_recommended_titles"],
            ["Joji", "Drishyam 2"],
        )

        self.assertEqual(
            [movie["title"] for movie in first.recommendations],
            ["Joji", "Drishyam 2"],
        )

        self.assertEqual(
            [movie["title"] for movie in second.recommendations],
            ["Manjummel Boys"],
        )

    @patch("scripts.conversation.conversation_manager.extract_intent")
    def test_clarification_does_not_call_recommendation_service(
        self, mock_extract
    ):

        mock_extract.return_value = self.make_intent(
            clarification_needed=True,
            clarification_question="Which language would you prefer?",
        )

        recommendation_service = Mock()

        manager = ConversationManager(
            recommendation_function=recommendation_service
        )

        result = manager.process_message(
            "Recommend me a movie."
        )

        self.assertEqual(result.next_step, "clarify")

        self.assertEqual(
            result.clarification_question,
            "Which language would you prefer?",
        )

        self.assertEqual(result.recommendations, [])

        recommendation_service.assert_not_called()


if __name__ == "__main__":
    unittest.main()
