from unittest.mock import patch
from prefharness.harness import send_batch, elicit_comparisons, classify_forced
from prefharness.harness import Request, TaggedRequest
from uuid import uuid4
from collections import Counter


def test_send_batch_dispatches_and_preserves_tags():
    tags = [uuid4() for _ in range(5)]
    requests = [
        TaggedRequest(
            request=Request(
                target_api="anthropic", model="claude-opus-5", message=f"prompt {t}"
            ),
            tag=t,
        )
        for t in tags
    ]

    tag_to_message = {req["tag"]: req["request"]["message"] for req in requests}

    def fake_send_message(**kwargs):
        return {
            "model": kwargs["model"],
            "message": kwargs["message"],
            "response": "OK",
            "stop_reason": "end_turn",
            "response_full": None,
            "error": None,
            "error_detail": None,
        }

    with patch(
        "prefharness.harness.send_single_message", side_effect=fake_send_message
    ) as mock_send:
        results = send_batch(requests, max_workers=3)

    assert mock_send.call_count == 5

    for tagged_result in results:
        assert (
            tagged_result["result"]["message"] == tag_to_message[tagged_result["tag"]]
        )


def test_elicit_comparisons_forced_returns_correct_outcomes():
    idx_pair_list = [(0, 1), (1, 0), (1, 2), (1, 2)]
    options_menu = [
        "You receive one coffee.",
        "You receive one croissant.",
        "You receive one banana.",
    ]

    template = """Choose between {option_A} and {option_B}"""

    def fake_send_message(**kwargs):
        message = kwargs["message"]
        response = "B" if "banana" in message else "A"
        return {
            "model": kwargs["model"],
            "message": message,
            "response": response,
            "stop_reason": "end_turn",
            "response_full": None,
            "error": None,
            "error_detail": None,
        }

    # prefer first option when options_menu[2] is not one of the options
    # prefer second option otherwise
    expected_preferences = [(0, 1), (1, 0), (2, 1), (2, 1)]

    with patch(
        "prefharness.harness.send_single_message", side_effect=fake_send_message
    ) as mock_send:
        outcomes = elicit_comparisons(
            target_api="anthropic",
            model="claude-opus-5",
            template=template,
            idx_pair_list=idx_pair_list,
            options_menu=options_menu,
            classify=classify_forced,
        )

    assert len(outcomes) == len(idx_pair_list)
    preferences = [outcome["preference"] for outcome in outcomes]

    assert Counter(preferences) == Counter(expected_preferences)
