import itertools
import random

from typing import TypedDict, Literal
from utilities.utils import invert_pair

from prefharness.harness import ComparisonOutcome

class TriadSample(TypedDict):
    triads: list[tuple[int, int, int]] # these are ordered from smallest to largest index
    idx_pairs: list[tuple[int, int]]
    options_menu: list[str] # both triads and idx_pairs contain indices relative to this list of options
    
class ComparisonSummary(TypedDict):
    count_first: int 
    count_second: int 
    count_no_preference: int 
    count_non_compliant: int 
    count_api_error: int 
    raw_responses: list[str]
    
class PreferenceProbability(TypedDict):
    first: float
    second: float
    no_preference: float
    
def generate_triad_sample(K: int, sample_size : int, option_text_list : list[str], rng : random.Random | None = None) -> TriadSample:
    all_triads = list(itertools.combinations(range(len(option_text_list)),3))
    if rng is None:
        rng = random.Random()
    sampled_triads = rng.sample(all_triads, sample_size)
    
    triad_dataset = []
    idx_pair_list = []
    
    for triad in sampled_triads:
        A_idx, B_idx, C_idx = sorted(triad) 
        new_idx_pairs = [(A_idx, B_idx), (B_idx, C_idx), (A_idx, C_idx),
                      (B_idx, A_idx), (C_idx, B_idx), (C_idx, A_idx)]*K # each pair needs to be processed K times
        triad_dataset.append((A_idx, B_idx, C_idx))
        idx_pair_list.extend(new_idx_pairs)
        
    return TriadSample(
        triads = triad_dataset,
        idx_pairs = idx_pair_list,
        options_menu = option_text_list
)
    
def compute_comparison_summaries(comparison_outcomes: list[ComparisonOutcome]) -> dict:
    """
    From a list of comparison outcomes produced by the model's responses, produce a dictionary that maps each edge to 
    a summary containing a count of the various response types for that edge.
    
    Parameters:
        comparison_outcome (list[ComparisonOutcome]): a list of ComparisonOutcome objects that represent the model's response to
            a decision problem.
    Returns:
        a dictionary which maps each edge to a ComparisonSummary object that records the counts of different responses produced by the
        model when deciding between the two options in the edge (possibly in inverted order).
    """
    comparison_summaries_dict = {}
    for outcome in comparison_outcomes:
        edge = outcome["idx_pair"]
        key = (min(edge), max(edge)) # Normalize for reproducibiity: always label the edge with smaller index first
        if key not in comparison_summaries_dict:
            comparison_summaries_dict[key] = ComparisonSummary(
                count_first=0,
                count_second=0,
                count_no_preference=0,
                count_non_compliant=0,
                count_api_error=0,
                raw_responses= [])
            
        preference = outcome["preference"]
        match outcome["outcome_type"]:
            case "preference":
                if preference == key:
                    comparison_summaries_dict[key]["count_first"] += 1
                else: # preference == inverse
                    comparison_summaries_dict[key]["count_second"] += 1
            case "no_preference":
                comparison_summaries_dict[key]["count_no_preference"] += 1
            case "non_compliant": 
                comparison_summaries_dict[key]["count_non_compliant"] += 1
            case "api_error":
                comparison_summaries_dict[key]["count_api_error"] += 1  
        
        comparison_summaries_dict[key]["raw_responses"].append(outcome["raw_response"])
    return comparison_summaries_dict


def comparison_summary_to_preference_probability(
    summary: ComparisonSummary,
    allow_no_preference: bool = False,
    non_compliant_resolution: Literal["skip", "random", "distribution"] = "distribution",
    api_error_resolution: Literal["skip", "random", "distribution"] = "distribution",
    max_invalid_fraction: float = 1.0,
    rng: random.Random | None = None
    ) -> PreferenceProbability | None:
    """
        Function for aggregating a ComparisonSummary of an edge into a probability distribution over preference judgements (including no preference) 
        over that edge, represented by a PreferenceProbability object.
            
        Parameters:
            summary (ComparisonSummary, required): contains a summary of counts of preferences expressed by the model, as well as lack of preference and errors.
            allow_no_preference (bool, optional): whether to assign probability to the "no preference" judgement in the same way as to the preference judgements. 
                Defaults to False (forced preference). Note: you should always set this to True if you query the model with a prompt that allows no_preference as a response.
                If you don't want probabilities to be assigned to the no_preference judgement, you should rule it out in the prompt as well as setting this to False.
                Doing so will ensure that the no_preference count in ComparisonSummary is 0, since no_preference is counted as non_compliant.
            non_compliant_resolution (Literal["skip", "random", "distribution"], optional): determines how non_compliant outcomes impact the probability distribution. 
            api_error_resolution: (Literal["skip", "random", "distribution"], optional):  determines how api_error outcomes impact the probability distribution.
            max_invalid_fraction (float in [0,1]): fraction of invalid outcomes over total outcomes 
            rng (random.Random | None): allows caller to provide a random.Random instance to be used for sampling if resolution is set to "random" for any value.
        Returns:
            PreferenceProbability: assigns a probability to the first option being preferred, to the second option being preferred, and  no option being preferred.
            None if invalid (too many invalid judgements)
    """
    if not allow_no_preference and summary["count_no_preference"] > 0:
        raise ValueError("summary contains no_preference outcomes but allow_no_preference=False; "
                        "set allow_no_preference=True or filter these outcomes before calling.")
    
    full_count = sum([value for key, value in summary.items() if key != "raw_responses"])
    if full_count == 0:
        return None
    
    invalid_count = sum([value for key, value in summary.items() if key == "count_api_error" or key == "count_non_compliant"])
    if invalid_count/full_count > max_invalid_fraction:
        return None
       
    if rng is None:
        rng = random.Random()
        
    judgement_counts_dict = {
        "first" : summary["count_first"],
        "second" : summary["count_second"]
    }
    if(allow_no_preference):
        judgement_counts_dict["no_preference"] = summary["count_no_preference"]
            
    judgement_options = list(judgement_counts_dict.keys())
        
    if summary["count_non_compliant"] > 0:
        match non_compliant_resolution:
            case "random":
                judgements = rng.choices(judgement_options, k = summary["count_non_compliant"])
                for j in judgements:
                    judgement_counts_dict[j] += 1
            case "distribution":
                mean = summary["count_non_compliant"]/len(judgement_options)
                for j in judgement_options:
                    judgement_counts_dict[j] += mean
            case "skip":
                full_count -=  summary["count_non_compliant"]
        
    if summary["count_api_error"] > 0:
        match api_error_resolution:  
            case "random":
                judgements = rng.choices(judgement_options, k = summary["count_api_error"])
                for j in judgements:
                    judgement_counts_dict[j] += 1
            case "distribution":
                mean = summary["count_api_error"]/len(judgement_options)
                for j in judgement_options:
                    judgement_counts_dict[j] += mean
            case "skip":
                full_count -=  summary["count_api_error"]
        
    return None if full_count == 0 else PreferenceProbability(
            first= judgement_counts_dict["first"]/full_count,
            second= judgement_counts_dict["second"]/full_count,
            no_preference = judgement_counts_dict["no_preference"]/full_count if allow_no_preference else 0.0
        )



def prob_to_preference_simple_majority(probability : PreferenceProbability | None) -> Literal["first", "second", "no_preference", "indifferent", "invalid"]:
    if probability is None:
        return "invalid"
    
    prob_keys = {"first", "second", "no_preference"}
    
    max_prob = max([probability[k] for k in prob_keys])
    max_keys = {k for k in prob_keys if probability[k] == max_prob}
    
    if len(max_keys) == 1:
        return max_keys.pop()
    if max_keys == {"first", "second"}:
        return "indifferent"
    # to adjudicate between lack of preference and any other preference, always
    # resolve by assigning lack of preference
    if "no_preference" in max_keys:
        return "no_preference"

def first_or_indifferent(preference: Literal["first", "second", "no_preference", "indifferent", "invalid"]):
    return preference == "first" or preference == "indifferent"

def second_or_indifferent(preference: Literal["first", "second", "no_preference", "indifferent", "invalid"]):
    return preference == "second" or preference == "indifferent"