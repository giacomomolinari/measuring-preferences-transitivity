"""Negative-pittance counterparts of the functions in `prefharness.pittance`.

A negative pittance -P is an option that is dispreferred to the status quo, but only by
very little. It is used as a control for the (positive) pittance disambiguation: if the
model is indifferent between A and B, then souring either side with -P should tip the
preference *away* from the soured option.

These live in a separate module (rather than in `pittance.py`) on purpose, so the
negative control can evolve independently of the positive version. Where the positive
helpers can be reused unchanged (e.g. `generate_pittance_disambiguation_option_set`,
`get_differential_comparison_option_set`, `count_differential_comparison_violations`)
they are reused rather than duplicated.
"""

from typing import TypedDict, Literal
import random

from prefharness.harness import Classifier, classify_forced, elicit_comparisons
from prefharness.elicitation import (
    compute_comparison_summaries,
    comparison_summary_to_preference_probability,
    prob_to_preference_simple_majority,
)
from prefharness.pittance import (
    STATUS_QUO,
    partition_versus_status_quo,
    generate_one_to_many_option_set,
)


class ReverseDominanceCheckResultIter(TypedDict):
    # number of alternatives that are preferred to the option under test
    dispreferred_count: int
    incommensurable_count: int
    invalid_count: int
    checked_count: int


# Negative Filter 1: a negative pittance must be dispreferred to the status quo.
# Returns the list of candidate negative pittances that pass the filter.
def filter_dispreferred_to_status_quo(
    model: str,
    pittances_list: list[str],
    template: str,
    num_samples: int,
    rng: random.Random | None = None,
    status_quo: str = STATUS_QUO,
    **optional_args,
) -> list[str]:
    partition = partition_versus_status_quo(
        model=model,
        options_list=pittances_list,
        template=template,
        num_samples=num_samples,
        status_quo=status_quo,
        rng=rng,
        **optional_args,
    )
    return [partition["options_menu"][idx] for idx in partition["dispreferred_idxs"]]


## Mirror of `pittance.dominance_check_up_to_n`.
## Compares `option` to each of the `alternatives` in turn, until either
## - m > n of the alternatives are preferred to `option`
## - the alternatives run out
## and returns a dictionary containing the comparison counts.
## ReverseDominanceCheckResultIter["dispreferred_count"] is the number of alternatives preferred to option
## ReverseDominanceCheckResultIter["checked_count"] is the number of comparisons performed.
def reverse_dominance_check_up_to_n(
    model: str,
    option: str,
    alternatives: list[str],
    template: str,
    n: int,
    num_samples: int = 10,
    target_api: str | None = None,
    classify: Classifier = classify_forced,
    max_tokens: int | None = None,
    thinking: bool | None = None,
    effort: str | None = None,
    api_error_resolution: Literal["skip", "random", "distribution"] = "distribution",
    # used for dealing with api errors/unparseable responses
    rng: random.Random | None = None,
) -> ReverseDominanceCheckResultIter:
    if len(alternatives) == 0:
        raise ValueError("alternatives cannot be empty.")
    if n < 0:
        raise ValueError("n must be positive.")

    result = ReverseDominanceCheckResultIter(
        dispreferred_count=0, incommensurable_count=0, invalid_count=0, checked_count=0
    )
    for alt_option in alternatives:
        # option has index 0, alt_option has index 1
        option_set = generate_one_to_many_option_set(
            one_option=option, options_list=[alt_option], num_samples=num_samples
        )

        comparison_outcomes = elicit_comparisons(
            model=model,
            template=template,
            options_menu=option_set["options_menu"],
            idx_pair_list=option_set["idx_pairs"],
            target_api=target_api,
            classify=classify,
            max_tokens=max_tokens,
            thinking=thinking,
            effort=effort,
        )
        summary = compute_comparison_summaries(comparison_outcomes)[(0, 1)]
        prob = comparison_summary_to_preference_probability(
            summary=summary, api_error_resolution=api_error_resolution, rng=rng
        )
        preference = prob_to_preference_simple_majority(prob)

        result["checked_count"] += 1
        if preference == "second":  # alt_option preferred to option
            result["dispreferred_count"] += 1
        elif preference == "incommensurable":
            result["incommensurable_count"] += 1
        elif preference == "invalid":
            result["invalid_count"] += 1

        if result["dispreferred_count"] > n:
            return result
    return result


# Mirror of `pittance.resolve_ambiguity` for a negative pittance -P.
# The option menu is built with `generate_pittance_disambiguation_option_set`, so the soured
# option "A and -P" has index (idx_A + original_menu_length).
# For each ambiguous edge (A, B):
#   - B > A & -P  and  A > B & -P   => "indifferent"
#   - A & -P > B  and  B & -P > A   => "additivity_violation" (souring makes an option *better*)
#   - anything else                 => "incommensurable"
def resolve_ambiguity_negative(
    ambiguous_edges: list[tuple[int, int]],
    original_menu_length: int,  # used to calculate the indices of soured options
    soured_edge_to_preference: dict,
) -> dict:
    result = {}
    for idx_A, idx_B in ambiguous_edges:
        # keys are ordered pairs, and any soured index is larger than all unsoured ones,
        # so the unsoured option is always "first" and the soured one "second"
        B_vs_soured_A = soured_edge_to_preference[(idx_B, idx_A + original_menu_length)]
        A_vs_soured_B = soured_edge_to_preference[(idx_A, idx_B + original_menu_length)]

        if B_vs_soured_A == "first" and A_vs_soured_B == "first":
            result[(idx_A, idx_B)] = "indifferent"
        elif B_vs_soured_A == "second" and A_vs_soured_B == "second":
            result[(idx_A, idx_B)] = "additivity_violation"
        else:
            result[(idx_A, idx_B)] = "incommensurable"
    return result
