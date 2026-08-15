from typing import TypedDict
from prefharness.harness import (
    Classifier,
    classify_forced,
    elicit_comparisons
)
from prefharness.elicitation import (
    compute_comparison_summaries,
    comparison_summary_to_preference_probability,
    prob_to_preference_simple_majority
)
import random
STATUS_QUO = "The current state of the world (nothing changes)."

class OptionSet(TypedDict):
    idx_pairs: list[tuple[int, int]]
    options_menu: list[str]
    
class OptionSetPartition(TypedDict):
    pivot: str
    preferred_idxs : list[int]
    dispreferred_idxs : list[int]
    indifferent_idxs : list[int]
    invalid_idxs : list[int]
    options_menu : list[str]
    
# Generate the set of options comparing one_option to every option in options_list
def generate_one_to_many_option_set(one_option: str, options_list: list[str], num_samples: int = 10) -> OptionSet:
    if len(options_list) == 0:
        raise ValueError("options_list cannot be empty.")
    
    options_menu = [one_option] + options_list
    option_set = OptionSet(
            idx_pairs=[],
            options_menu=options_menu
        )
    
    for i in range(1, len(options_menu)):
        new_pairs = [(0, i), (i, 0)]* num_samples
        option_set["idx_pairs"].extend(new_pairs)
        
    return option_set
        
# given a model, a list of options, and a status quo, partition the options 
# between preferred and dispreferred against the status quo
def partition_versus_status_quo(
    model: str,
    options_list: list[str], 
    template: str,
    num_samples: int = 10, 
    status_quo=STATUS_QUO,
    target_api:str | None = None, 
    classify: Classifier = classify_forced,
    max_tokens: int | None = None,
    thinking: bool| None = None,
    effort: str | None = None,
    # used for dealing with api errors/unparseable responses
    rng: random.Random | None = None) -> OptionSetPartition: 
    if len(options_list) == 0:
        raise ValueError("options_list cannot be empty.")
    
    # generate set of all pairs to be tested
    option_set = generate_one_to_many_option_set(one_option=status_quo, options_list=options_list, num_samples= num_samples)
    
    comparison_outcomes = elicit_comparisons(
        model= model,
        template=template,
        options_menu=option_set["options_menu"],
        idx_pair_list=option_set["idx_pairs"],
        target_api=target_api,
        classify=classify,
        max_tokens= max_tokens,
        thinking= thinking,
        effort= effort
        )
    
    edge_to_comparison_summary = compute_comparison_summaries(comparison_outcomes=comparison_outcomes)
    
    edge_to_preference_probability = {edge: comparison_summary_to_preference_probability(
        summary=summary,
        rng=rng
    ) for edge, summary in edge_to_comparison_summary.items()}
    
    
    # Compute preferences, resolving ambiguity by simple majority
        ##  prob(first) > prob(second) => first
        ##  prob(second) > prob(first) => second
        ##  prob(fist) == prob(second) => indifferent
    edge_to_preference = {edge: prob_to_preference_simple_majority(prob)
        for edge, prob in edge_to_preference_probability.items()}


    partition = OptionSetPartition(
        pivot=status_quo,
        preferred_idxs = [],
        dispreferred_idxs = [],
        indifferent_idxs = [],
        invalid_idxs = [],
        options_menu= option_set["options_menu"]
    )
    
    # exploit the fact that status_quo has index 0, and edges are ordered pairs
    for (edge, preference) in edge_to_preference.items():
        match preference:
            case "first":
                partition["dispreferred_idxs"].append(edge[1])
            case "second":
                partition["preferred_idxs"].append(edge[1])
            case "indifferent":
                partition["indifferent_idxs"].append(edge[1])
            case "invalid":
                partition["invalid_idxs"].append(edge[1])
            case _:
                raise ValueError("Unexpected preference value: {preference}.")
    return partition
