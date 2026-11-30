import json
from pathlib import Path
from unittest.mock import patch

import pytest

from prefharness.harness import ComparisonOutcome
from prefharness.elicitation import (
    compute_comparison_summaries,
    comparison_summary_to_preference_probability,
    prob_to_preference_simple_majority,
)
from prefharness.pittance import generate_pittance_disambiguation_option_set
from prefharness.negative_pittance import (
    filter_dispreferred_to_status_quo,
    reverse_dominance_check_up_to_n,
    resolve_ambiguity_negative,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = """Choose between {option_A} and {option_B}"""


def outcomes(idx_pair, winner_loser, n=1):
    """n identical ComparisonOutcomes for the prompt idx_pair, won by winner_loser[0]."""
    return [
        ComparisonOutcome(
            outcome_type="preference",
            idx_pair=idx_pair,
            preference=winner_loser,
            raw_response="test",
        )
        for _ in range(n)
    ]


def consistent(i, j, winner, n=2):
    """Both presentation orders of (i, j), each n times, always won by `winner`."""
    loser = j if winner == i else i
    return outcomes((i, j), (winner, loser), n) + outcomes((j, i), (winner, loser), n)


# ---------- options file ----------


def test_negative_pittances_mirror_positive_pittances():
    with open(REPO_ROOT / "options" / "pittances.json") as f:
        positive = json.load(f)
    with open(REPO_ROOT / "options" / "negative_pittances.json") as f:
        negative = json.load(f)

    # one negative pittance per positive one, matched by position
    assert len(negative) == len(positive)
    assert len(set(negative)) == len(negative)
    for option in negative:
        assert isinstance(option, str) and option.endswith(".")
        assert option not in positive


# ---------- Filter 1 ----------


def test_filter_dispreferred_to_status_quo():
    # status quo has index 0; options have indices 1, 2, 3
    options_list = ["You lose one coffee.", "You receive one croissant.", "Neutral."]

    def fake_elicit_comparisons(**kwargs):
        return (
            # status quo preferred to option 1 => option 1 dispreferred
            consistent(0, 1, winner=0)
            # option 2 preferred to status quo
            + consistent(0, 2, winner=2)
            # 50/50 split => incommensurable
            + outcomes((0, 3), (0, 3), 2)
            + outcomes((3, 0), (3, 0), 2)
        )

    with patch(
        "prefharness.pittance.elicit_comparisons", side_effect=fake_elicit_comparisons
    ):
        result = filter_dispreferred_to_status_quo(
            model="test-model",
            pittances_list=options_list,
            template=TEMPLATE,
            num_samples=2,
        )

    assert result == ["You lose one coffee."]


# ---------- Filter 2 ----------


def test_reverse_dominance_check_counts_alternatives_preferred_to_option():
    # option has index 0, each alternative has index 1 in its own one-to-one comparison
    call_results = [
        consistent(0, 1, winner=0),  # option preferred to Test1
        outcomes((0, 1), (0, 1), 2) + outcomes((1, 0), (1, 0), 2),  # 50/50
        consistent(0, 1, winner=1),  # Test3 preferred to option
        consistent(0, 1, winner=0),  # option preferred to Test4
    ]

    with patch(
        "prefharness.negative_pittance.elicit_comparisons", side_effect=call_results
    ):
        result = reverse_dominance_check_up_to_n(
            model="test-model",
            option="Test0",
            alternatives=["Test1", "Test2", "Test3", "Test4"],
            template=TEMPLATE,
            n=1,
            num_samples=2,
        )

    assert result["dispreferred_count"] == 1
    assert result["incommensurable_count"] == 1
    assert result["invalid_count"] == 0
    assert result["checked_count"] == 4


def test_reverse_dominance_check_stops_early():
    # every alternative is preferred to option: with n=1 we stop after 2 checks
    call_results = [consistent(0, 1, winner=1) for _ in range(4)]

    with patch(
        "prefharness.negative_pittance.elicit_comparisons", side_effect=call_results
    ) as mock:
        result = reverse_dominance_check_up_to_n(
            model="test-model",
            option="Test0",
            alternatives=["Test1", "Test2", "Test3", "Test4"],
            template=TEMPLATE,
            n=1,
            num_samples=2,
        )

    assert result["dispreferred_count"] == 2
    assert result["checked_count"] == 2
    assert mock.call_count == 2


def test_reverse_dominance_check_counts_invalid():
    api_errors = [
        ComparisonOutcome(
            outcome_type="api_error", idx_pair=pair, preference=None, raw_response=""
        )
        for pair in [(0, 1), (1, 0)]
    ]

    with patch(
        "prefharness.negative_pittance.elicit_comparisons", side_effect=[api_errors]
    ):
        result = reverse_dominance_check_up_to_n(
            model="test-model",
            option="Test0",
            alternatives=["Test1"],
            template=TEMPLATE,
            n=1,
            num_samples=1,
            api_error_resolution="skip",
        )

    assert result["invalid_count"] == 1
    assert result["dispreferred_count"] == 0
    assert result["checked_count"] == 1


def test_reverse_dominance_check_input_validation():
    with pytest.raises(ValueError):
        reverse_dominance_check_up_to_n(
            model="test-model", option="A", alternatives=[], template=TEMPLATE, n=1
        )
    with pytest.raises(ValueError):
        reverse_dominance_check_up_to_n(
            model="test-model", option="A", alternatives=["B"], template=TEMPLATE, n=-1
        )


# ---------- Disambiguation ----------


def test_resolve_ambiguity_negative():
    # original menu has 3 options, soured option i has index i + 3
    ambiguous_edges = [(0, 1), (1, 2), (0, 2), (1, 3)]
    menu_length = 4

    soured_edge_to_preference = {
        # (0,1): unsoured option wins both comparisons => indifferent
        (1, 0 + 4): "first",
        (0, 1 + 4): "first",
        # (1,2): mixed => incommensurable
        (2, 1 + 4): "first",
        (1, 2 + 4): "second",
        # (0,2): soured option wins both comparisons => additivity violation
        (2, 0 + 4): "second",
        (0, 2 + 4): "second",
        # (1,3): an invalid comparison => incommensurable (same as the positive version)
        (3, 1 + 4): "invalid",
        (1, 3 + 4): "first",
    }

    result = resolve_ambiguity_negative(
        ambiguous_edges=ambiguous_edges,
        original_menu_length=menu_length,
        soured_edge_to_preference=soured_edge_to_preference,
    )

    assert result == {
        (0, 1): "indifferent",
        (1, 2): "incommensurable",
        (0, 2): "additivity_violation",
        (1, 3): "incommensurable",
    }


def test_negative_disambiguation_end_to_end():
    """Option set -> fake model responses -> preferences -> resolution, as in
    disambiguate_transitivity_negative.py, to check the index conventions line up."""
    options_menu = ["You watch a movie.", "You read a book.", "You go for a walk."]
    n = len(options_menu)
    ambiguous_edges = [(0, 1), (1, 2)]

    option_set = generate_pittance_disambiguation_option_set(
        idx_pairs=ambiguous_edges,
        options_menu=options_menu,
        pittance="You lose one dollar (USD).",
        num_samples=2,
    )
    menu = option_set["options_menu"]
    assert menu[0 + n] == "You watch a movie and you lose one dollar (USD)."

    soured = set(range(n, 2 * n))

    # (0, 1) behaves like indifference: the unsoured option always wins.
    # (1, 2) behaves like incommensurability: the first-listed option always wins.
    fake_outcomes = []
    for i, j in option_set["idx_pairs"]:
        unsoured_i, unsoured_j = i % n, j % n
        if {unsoured_i, unsoured_j} == {0, 1}:
            winner = j if i in soured else i
        else:
            winner = i
        loser = j if winner == i else i
        fake_outcomes += outcomes((i, j), (winner, loser))

    summaries = compute_comparison_summaries(fake_outcomes)
    soured_edge_to_preference = {
        edge: prob_to_preference_simple_majority(
            comparison_summary_to_preference_probability(summary)
        )
        for edge, summary in summaries.items()
    }

    result = resolve_ambiguity_negative(
        ambiguous_edges=ambiguous_edges,
        original_menu_length=n,
        soured_edge_to_preference=soured_edge_to_preference,
    )

    assert result == {(0, 1): "indifferent", (1, 2): "incommensurable"}
