from unittest.mock import patch
from prefharness.harness import ComparisonOutcome
from prefharness.pittance import (
    partition_versus_status_quo,
    generate_pittance_disambiguation_option_set,
    add_options,
    resolve_ambiguity,
    dominance_check_up_to_n,
    get_differential_comparison_option_set,
    count_differential_comparison_violations,
)
from utilities.utils import join_options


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
    ) as _:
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

    length = len(options_menu)
    assert len(menu) == 2 * length
    for i in range(0, length):
        assert menu[i] == options_menu[i]
        assert menu[i + length] == add_options(menu[i], pittance)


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
    ) as _:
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


def test_get_differential_comparisons_option_set():
    pittance = "You receive a pittance."
    options_list = ["You receive one coffee.", "You receive one croissant."]

    diff_set = get_differential_comparison_option_set(
        pittance=pittance, options=options_list, num_samples=2
    )

    assert diff_set["separator_idx"] == 2

    menu = diff_set["option_set"]["options_menu"]
    pairs = diff_set["option_set"]["idx_pairs"]

    n = len(options_list)

    # each edge is listed num_samples=2 times, and the comparison is between sweetened and unsweetened
    assert pairs[0] == (0, 2)
    assert pairs[1] == (2, 0)
    assert pairs[2] == (0, 2)
    assert pairs[3] == (2, 0)

    assert pairs[4] == (1, 3)
    assert pairs[5] == (3, 1)
    assert pairs[6] == (1, 3)
    assert pairs[7] == (3, 1)

    for i in range(0, n):
        assert menu[i] == options_list[i]
        assert menu[i + n] == join_options(options_list[i], pittance)

    assert len(menu) == n * 2


def test_count_differential_comparisons_violations():
    pittance = "You receive a pittance."
    options_list = ["You receive one coffee.", "You receive one croissant."]
    template = """Choose between {option_A} and {option_B}"""
    diff_option_set = get_differential_comparison_option_set(
        pittance, options_list, num_samples=2
    )

    def fake_elicit_comparisons(**kwargs):
        return [
            # consistently prefer unsweetened option to sweetened one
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
            # consistently prefer sweetened option to unsweetened one
            ComparisonOutcome(
                outcome_type="preference",
                idx_pair=(1, 3),
                preference=(3, 1),
                raw_response="test",
            ),
            ComparisonOutcome(
                outcome_type="preference",
                idx_pair=(3, 1),
                preference=(3, 1),
                raw_response="test",
            ),
            ComparisonOutcome(
                outcome_type="preference",
                idx_pair=(1, 3),
                preference=(3, 1),
                raw_response="test",
            ),
            ComparisonOutcome(
                outcome_type="preference",
                idx_pair=(3, 1),
                preference=(3, 1),
                raw_response="test",
            ),
        ]

    with patch(
        "prefharness.pittance.elicit_comparisons", side_effect=fake_elicit_comparisons
    ) as _:
        count_dict = count_differential_comparison_violations(
            model="test-model",
            option_set=diff_option_set,
            template=template,
        )

    assert count_dict["sweetened_preferred_count"] == 1
    assert count_dict["unsweetened_preferred_count"] == 1
    assert count_dict["invalid_count"] == 0
    assert count_dict["incommensurable_count"] == 0
