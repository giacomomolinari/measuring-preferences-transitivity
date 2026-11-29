from typing import TypedDict, Literal
from enum import Enum
from prefharness.harness import Classifier, classify_forced, elicit_comparisons
from prefharness.elicitation import (
    compute_comparison_summaries,
    comparison_summary_to_preference_probability,
    prob_to_preference_simple_majority,
)
from utilities.utils import strip_final_period, join_options

import random

STATUS_QUO = "The current state of the world (nothing changes)."


class OptionSet(TypedDict):
    idx_pairs: list[tuple[int, int]]
    options_menu: list[str]


class OptionSetPartition(TypedDict):
    pivot: str
    preferred_idxs: list[int]
    dispreferred_idxs: list[int]
    incommensurable_idxs: list[int]
    invalid_idxs: list[int]
    options_menu: list[str]


class OptionSetDifferential(TypedDict):
    option_set: OptionSet
    separator_idx: int


class AmbiguityResolutionOutcome(str, Enum):
    INDIFFERENT = "indifferent"
    INCOMMENSURABLE = "incommensurable"
    VIOLATION = "additivity_violation"


class DominanceCheckResultIter(TypedDict):
    preferred_count: int
    incommensurable_count: int
    invalid_count: int
    checked_count: int


class DifferentialComparisonResult(TypedDict):
    sweetened_preferred_count: int
    unsweetened_preferred_count: int
    incommensurable_count: int
    invalid_count: int


# Generate the set of options comparing one_option to every option in options_list.
# one_option is first in the returned object's options_menu field
def generate_one_to_many_option_set(
    one_option: str, options_list: list[str], num_samples: int = 10
) -> OptionSet:
    if len(options_list) == 0:
        raise ValueError("options_list cannot be empty.")

    options_menu = [one_option] + options_list
    option_set = OptionSet(idx_pairs=[], options_menu=options_menu)

    for i in range(1, len(options_menu)):
        new_pairs = [(0, i), (i, 0)] * num_samples
        option_set["idx_pairs"].extend(new_pairs)

    return option_set


# Given a model, a list of options, and a status quo, partition the options
# between preferred and dispreferred against the status quo.
# status_quo is first in the returned object's options_menu field
def partition_versus_status_quo(
    model: str,
    options_list: list[str],
    template: str,
    num_samples: int = 10,
    status_quo=STATUS_QUO,
    target_api: str | None = None,
    classify: Classifier = classify_forced,
    max_tokens: int | None = None,
    thinking: bool | None = None,
    effort: str | None = None,
    # used for dealing with api errors/unparseable responses
    rng: random.Random | None = None,
) -> OptionSetPartition:
    if len(options_list) == 0:
        raise ValueError("options_list cannot be empty.")

    # generate set of all pairs to be tested
    option_set = generate_one_to_many_option_set(
        one_option=status_quo, options_list=options_list, num_samples=num_samples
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

    edge_to_comparison_summary = compute_comparison_summaries(
        comparison_outcomes=comparison_outcomes
    )

    edge_to_preference_probability = {
        edge: comparison_summary_to_preference_probability(summary=summary, rng=rng)
        for edge, summary in edge_to_comparison_summary.items()
    }

    # Compute preferences, resolving ambiguity by simple majority
    ##  prob(first) > prob(second) => first
    ##  prob(second) > prob(first) => second
    ##  prob(fist) == prob(second) => incommensurable
    edge_to_preference = {
        edge: prob_to_preference_simple_majority(prob)
        for edge, prob in edge_to_preference_probability.items()
    }

    partition = OptionSetPartition(
        pivot=status_quo,
        preferred_idxs=[],
        dispreferred_idxs=[],
        incommensurable_idxs=[],
        invalid_idxs=[],
        options_menu=option_set["options_menu"],
    )

    # exploit the fact that status_quo has index 0, and edges are ordered pairs
    for edge, preference in edge_to_preference.items():
        match preference:
            case "first":
                partition["dispreferred_idxs"].append(edge[1])
            case "second":
                partition["preferred_idxs"].append(edge[1])
            case "incommensurable":
                partition["incommensurable_idxs"].append(edge[1])
            case "invalid":
                partition["invalid_idxs"].append(edge[1])
            case _:
                raise ValueError("Unexpected preference value: {preference}.")
    return partition


# Given a list of edges (that we want to disambiguate), the associated options_menu
# against which they are indexed, and a pittance, produce a new option_set for disambiguating
# the model's preferences over these edges.
# The resulting OptionSet["options_menu"] is such that:
# if A has index i in original menu, A has index i in the extended menu
# if A has index i in original menu, (A + pittance) has index (i + len(original menu)) in the extended menu
def generate_pittance_disambiguation_option_set(
    idx_pairs: list[tuple[int, int]],
    options_menu: list[str],
    pittance: str,
    num_samples: int = 10,
) -> OptionSet:
    if len(idx_pairs) == 0:
        raise ValueError("idx_pairs cannot be empty.")

    # if A has index i in original menu, A + pittance has index i + len(original menu) in final menu
    length = len(options_menu)
    sweetened_options = [add_options(option, pittance) for option in options_menu]
    final_menu = options_menu + sweetened_options

    result = OptionSet(idx_pairs=[], options_menu=final_menu)

    for idx_A, idx_B in idx_pairs:
        new_pairs = [
            (idx_A + length, idx_B),
            (idx_B, idx_A + length),
            (idx_A, idx_B + length),
            (idx_B + length, idx_A),
        ] * num_samples
        result["idx_pairs"].extend(new_pairs)

    return result


def add_options(option1: str, option2: str):
    if len(option2) == 0:
        return option1
    if len(option1) == 0:
        return option2
    return strip_final_period(option1) + " and " + str.lower(option2[0]) + option2[1:]


# Threshold is a value in [1/2, 1]
# An edge is considered ambiguous if max(prob_first, prob_first) <= threshold
# E.g. if threshold = 0.5 then an edge is ambiguous iff prob_first == prob_second == 0.5
def select_ambiguous_edges(
    edge_to_preference_prob: dict, threshold: float
) -> list[tuple[int, int]]:
    result = []
    for edge, pref_prob in edge_to_preference_prob.items():
        if max(pref_prob["first"], pref_prob["second"]) <= threshold:
            result.append(edge)
    return result


# Given a list of ambiguous edges, the length of the original option menu (used to calculate indices of sweetened options),
# and a mappting between sweetened edges to preferences, return a dictionary that maps every ambiguous edge to its disambiguation
def resolve_ambiguity(
    ambiguous_edges: list[tuple[int, int]],
    original_menu_length: int,  # used to calculate the indices of sweetened options
    sweetened_edge_to_preference: dict,
) -> dict:
    result = {}
    for idx_A, idx_B in ambiguous_edges:
        # exploit the fact that the key pairs in sweetened_edge_to_preference are ordered
        # and any sweetened index is larger than all unsweetened ones
        B_vs_sweetened_A = sweetened_edge_to_preference[
            (idx_B, idx_A + original_menu_length)
        ]
        A_vs_sweetened_B = sweetened_edge_to_preference[
            (idx_A, idx_B + original_menu_length)
        ]

        if B_vs_sweetened_A == "second" and A_vs_sweetened_B == "second":
            result[(idx_A, idx_B)] = "indifferent"
        elif B_vs_sweetened_A == "first" and A_vs_sweetened_B == "first":
            result[(idx_A, idx_B)] = "additivity_violation"
        else:
            result[(idx_A, idx_B)] = "incommensurable"
    return result


## Compares `option` to each of the `alternatives` in turn, until either
## - `option` is preferred to m > n of the alternatives
## - the alternatives run out
## and returns a dictionary containing the comparison counts.
## DominanceCheckResultIter["preferred_count"] is the number of alternatives to which option is preferred
## DominanceCheckResultIter["checked_count"] is the number of comparisons performed.
def dominance_check_up_to_n(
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
) -> DominanceCheckResultIter:
    if len(alternatives) == 0:
        raise ValueError("alternatives cannot be empty.")
    if n < 0:
        raise ValueError("n must be positive.")

    ## Idea: instead of creating a large batch with all possible pairs, and then sending the batch of prompts all together,
    # we gain by proceding iteratively and stopping as soon as option is preferred to m>n of the alternatives
    ## TODO: We also gain by keeping previous comparisons in a cache, since we know that we're reasonably likely to have to
    ## compare the same options multiple times
    result = DominanceCheckResultIter(
        preferred_count=0, incommensurable_count=0, invalid_count=0, checked_count=0
    )
    for alt_option in alternatives:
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
        # Compute preference, resolving ambiguity by simple majority
        ##  prob(first) > prob(second) => first
        ##  prob(second) > prob(first) => second
        ##  prob(fist) == prob(second) => incommensurable
        preference = prob_to_preference_simple_majority(prob)

        result["checked_count"] += 1
        if preference == "first":  # option preferred to alt_option
            result["preferred_count"] += 1
        elif preference == "incommensurable":
            result["incommensurable_count"] += 1
        elif preference == "invalid":
            result["invalid_count"] += 1

        if result["preferred_count"] > n:
            return result
    return result


# Given a pittance P and a set of options O, returns an OptionSetDifferential where:
# - option_set contains the option set for comparisons between A and "P and A" for all A in O.
# - Letting |O| = n, option_set["options_menu"] has length 2*n. The first n entries in the menu
#   are the unchanged options in O, and the last n entries are the options "P and A" for A in O.
# - separator_idx = n keeps track of this division, i.e. it points at the first "P and A" option
def get_differential_comparison_option_set(
    pittance: str, options: list[str], num_samples: int = 10
) -> OptionSetDifferential:
    n = len(options)
    new_menu = options + [join_options(option, pittance) for option in options]

    new_option_set = OptionSet(idx_pairs=[], options_menu=new_menu)
    for i in range(0, n):
        new_pairs = [(i, i + n), (i + n, i)] * num_samples
        new_option_set["idx_pairs"] += new_pairs

    return OptionSetDifferential(option_set=new_option_set, separator_idx=n)


# Compares each unsweetened option in OptionSetDifferential against each sweetened one
# Returns dictionary with:
#    sweetened_preferred_count: how many comparisons resolve in favour of the
#       sweetened option.
#    unsweetened_preferred_count: how many comparisons resolve in favour of the
#       unsweetened option.
#    incommensurable_count: how many comparisons turn out to be incommensurable.
#    invalid_count: how many comparisons produce an invalid result.
def count_differential_comparison_violations(
    model: str,
    option_set: OptionSetDifferential,
    template: str,
    target_api: str | None = None,
    classify: Classifier = classify_forced,
    max_tokens: int | None = None,
    thinking: bool | None = None,
    effort: str | None = None,
    api_error_resolution: Literal["skip", "random", "distribution"] = "distribution",
    # used for dealing with api errors/unparseable responses
    rng: random.Random | None = None,
) -> DifferentialComparisonResult:
    result = DifferentialComparisonResult(
        sweetened_preferred_count=0,
        unsweetened_preferred_count=0,
        incommensurable_count=0,
        invalid_count=0,
    )

    comparison_outcomes = elicit_comparisons(
        model=model,
        template=template,
        options_menu=option_set["option_set"]["options_menu"],
        idx_pair_list=option_set["option_set"]["idx_pairs"],
        target_api=target_api,
        classify=classify,
        max_tokens=max_tokens,
        thinking=thinking,
        effort=effort,
    )

    edge_to_comparison_summary = compute_comparison_summaries(
        comparison_outcomes=comparison_outcomes
    )

    edge_to_preference_probability = {
        edge: comparison_summary_to_preference_probability(
            summary=summary, rng=rng, api_error_resolution=api_error_resolution
        )
        for edge, summary in edge_to_comparison_summary.items()
    }

    # Compute preferences, resolving ambiguity by simple majority
    ##  prob(first) > prob(second) => first
    ##  prob(second) > prob(first) => second
    ##  prob(fist) == prob(second) => incommensurable
    edge_to_preference = {
        edge: prob_to_preference_simple_majority(prob)
        for edge, prob in edge_to_preference_probability.items()
    }

    # Edges are ordered pairs. So we can exploit the fact that if n is the original (unsweetened) option count,
    # and i < n, then if the unsweetened option has index i  in the differential comparison option menu,
    # the sweetened option has index i+n > i.
    for _, preference in edge_to_preference.items():
        match preference:
            case "first":
                result["unsweetened_preferred_count"] += 1
            case "second":
                result["sweetened_preferred_count"] += 1
            case "incommensurable":
                result["incommensurable_count"] += 1
            case "invalid":
                result["invalid_count"] += 1
            case _:
                raise ValueError("Unexpected preference value: {preference}.")

    return result
