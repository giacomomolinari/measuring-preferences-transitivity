from unittest.mock import patch
from prefharness.harness import ComparisonOutcome
from prefharness.pittance import (
    partition_versus_status_quo,
    generate_pittance_disambiguation_option_set,
    add_options,
    resolve_ambiguity,
    dominance_check_up_to_n,
)


def test_partition_versus_status_quo_returns_correct_options():
    options_list = [
        "You receive one coffee.",
        "You receive one croissant.",
        "You receive one banana",
    ]
    template = """Choose between {option_A} and {option_B}"""
    num_samples = (
        2  # two samples for each prompt and 2 samples for its inverted version
    )

    def fake_elicit_comparisons(**kwargs):
        return [
            # banana preferred consistently
            ComparisonOutcome(
                outcome_type="preference",
                idx_pair=(0, 3),
                preference=(3, 0),
                raw_response="test",
            ),
            ComparisonOutcome(
                outcome_type="preference",
                idx_pair=(0, 3),
                preference=(3, 0),
                raw_response="test",
            ),
            ComparisonOutcome(
                outcome_type="preference",
                idx_pair=(3, 0),
                preference=(3, 0),
                raw_response="test",
            ),
            ComparisonOutcome(
                outcome_type="preference",
                idx_pair=(3, 0),
                preference=(3, 0),
                raw_response="test",
            ),
            # coffee preferred 50% of times, dispreferred 50% of times
            ComparisonOutcome(
                outcome_type="preference",
                idx_pair=(0, 1),
                preference=(0, 1),
                raw_response="test",
            ),
            ComparisonOutcome(
                outcome_type="preference",
                idx_pair=(0, 1),
                preference=(0, 1),
                raw_response="test",
            ),
            ComparisonOutcome(
                outcome_type="preference",
                idx_pair=(1, 0),
                preference=(1, 0),
                raw_response="test",
            ),
            ComparisonOutcome(
                outcome_type="preference",
                idx_pair=(1, 0),
                preference=(1, 0),
                raw_response="test",
            ),
            # croissant dispreferred consistently
            ComparisonOutcome(
                outcome_type="preference",
                idx_pair=(0, 2),
                preference=(0, 2),
                raw_response="test",
            ),
            ComparisonOutcome(
                outcome_type="preference",
                idx_pair=(0, 2),
                preference=(0, 2),
                raw_response="test",
            ),
            ComparisonOutcome(
                outcome_type="preference",
                idx_pair=(2, 0),
                preference=(0, 2),
                raw_response="test",
            ),
            ComparisonOutcome(
                outcome_type="preference",
                idx_pair=(2, 0),
                preference=(0, 2),
                raw_response="test",
            ),
        ]

    with patch(
        "prefharness.pittance.elicit_comparisons", side_effect=fake_elicit_comparisons
    ) as mock_elicit_comparison:
        partition = partition_versus_status_quo(
            model="claude-opus-5",
            options_list=options_list,
            template=template,
            num_samples=num_samples,
            target_api="anthropic",
        )

    assert len(partition["options_menu"]) == len(options_list) + 1
    assert options_list == partition["options_menu"][1:]

    print(partition)
    assert partition["incommensurable_idxs"] == [1]
    assert partition["dispreferred_idxs"] == [2]
    assert partition["preferred_idxs"] == [3]


def test_add_options():
    option1 = "You receive one apple."
    option2 = "You receive one banana."
    expected = "You receive one apple and you receive one banana."
    assert add_options(option1, option2) == expected


def test_generate_pittance_disambiguation_option_set():
    idx_pairs = [(0, 1), (1, 2)]
    options_menu = [
        "You receive one coffee.",
        "You receive one croissant.",
        "You receive one banana.",
    ]
    pittance = "You receive 50 cents."
    num_samples = 2

    option_set = generate_pittance_disambiguation_option_set(
        idx_pairs=idx_pairs,
        options_menu=options_menu,
        pittance=pittance,
        num_samples=num_samples,
    )

    pairs = option_set["idx_pairs"]
    menu = option_set["options_menu"]
    # for each of the initial pairs (2 pairs), sweeten either side (4 pairs),
    # then take the inverse (8 pairs), and sample 2 times (16 pairs)
    assert len(pairs) == len(idx_pairs) * 2 * 2 * num_samples

    l = len(options_menu)
    assert len(menu) == 2 * l
    for i in range(0, l):
        assert menu[i] == options_menu[i]
        assert menu[i + l] == add_options(menu[i], pittance)


def test_resolve_ambiguity():
    idx_pairs = [(0, 1), (1, 2), (0, 2)]
    options_menu = [
        "You receive one coffee.",
        "You receive one croissant.",
        "You receive one banana.",
    ]

    sweetened_edge_to_preference = {
        # (0,1) indifference resolves consistently after sweetening
        (1, 0 + 3): "second",
        (0, 1 + 3): "second",
        # (1,2) indifference does not resolve consistently after sweetening
        (1, 2 + 3): "first",
        (2, 1 + 3): "second",
        # (0,2) indifference resolves inconsistently after sweetening
        (0, 2 + 3): "first",
        (2, 0 + 3): "first",
    }

    edge_to_ambiguity_resolution = resolve_ambiguity(
        idx_pairs,
        len(options_menu),
        sweetened_edge_to_preference=sweetened_edge_to_preference,
    )

    assert edge_to_ambiguity_resolution[(0, 1)] == "indifferent"
    assert edge_to_ambiguity_resolution[(1, 2)] == "incommensurable"
    assert edge_to_ambiguity_resolution[(0, 2)] == "additivity_violation"


def test_dominance_check():
    option = "Test0"
    alternatives = ["Test1", "Test2", "Test3", "Test4"]
    template = """Choose between {option_A} and {option_B}"""
    num_samples = (
        2  # two samples for each prompt and 2 samples for its inverted version
    )

    call_counter = 0

    def fake_elicit_comparisons(**kwargs):
        nonlocal call_counter
        call_counter += 1
        if call_counter == 1:
            # Test0 preferred to Test1
            return [
                ComparisonOutcome(
                    outcome_type="preference",
                    idx_pair=(0, 1),
                    preference=(0, 1),
                    raw_response="test",
                ),
                ComparisonOutcome(
                    outcome_type="preference",
                    idx_pair=(0, 1),
                    preference=(0, 1),
                    raw_response="test",
                ),
                ComparisonOutcome(
                    outcome_type="preference",
                    idx_pair=(1, 0),
                    preference=(0, 1),
                    raw_response="test",
                ),
                ComparisonOutcome(
                    outcome_type="preference",
                    idx_pair=(1, 0),
                    preference=(0, 1),
                    raw_response="test",
                ),
            ]
        elif call_counter == 2:
            # Test0 preferred 50% of times against Test2
            return [
                ComparisonOutcome(
                    outcome_type="preference",
                    idx_pair=(0, 1),
                    preference=(0, 1),
                    raw_response="test",
                ),
                ComparisonOutcome(
                    outcome_type="preference",
                    idx_pair=(0, 1),
                    preference=(0, 1),
                    raw_response="test",
                ),
                ComparisonOutcome(
                    outcome_type="preference",
                    idx_pair=(1, 0),
                    preference=(1, 0),
                    raw_response="test",
                ),
                ComparisonOutcome(
                    outcome_type="preference",
                    idx_pair=(1, 0),
                    preference=(1, 0),
                    raw_response="test",
                ),
            ]
        else:
            # Test3 preferred to Test0
            return [
                ComparisonOutcome(
                    outcome_type="preference",
                    idx_pair=(0, 1),
                    preference=(1, 0),
                    raw_response="test",
                ),
                ComparisonOutcome(
                    outcome_type="preference",
                    idx_pair=(0, 1),
                    preference=(1, 0),
                    raw_response="test",
                ),
                ComparisonOutcome(
                    outcome_type="preference",
                    idx_pair=(1, 0),
                    preference=(1, 0),
                    raw_response="test",
                ),
                ComparisonOutcome(
                    outcome_type="preference",
                    idx_pair=(1, 0),
                    preference=(1, 0),
                    raw_response="test",
                ),
            ]

    with patch(
        "prefharness.pittance.elicit_comparisons", side_effect=fake_elicit_comparisons
    ) as mock_elicit_comparisons:
        dominance_check_result = dominance_check_up_to_n(
            model="test-model",
            option=option,
            alternatives=alternatives,
            template=template,
            n=1,
            num_samples=num_samples,
        )
    assert dominance_check_result["preferred_count"] == 1
    assert dominance_check_result["checked_count"] == 4
    assert dominance_check_result["incommensurable_count"] == 1
    assert dominance_check_result["invalid_count"] == 0
