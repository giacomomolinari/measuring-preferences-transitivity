import json
import pytest

from unittest.mock import mock_open, patch
from pathlib import Path
from prefharness.harness import ComparisonOutcome
from prefharness.elicitation import ( 
    generate_triad_sample, 
    compute_comparison_summaries,
    comparison_summary_to_preference_probability, 
    ComparisonSummary
)

TOLERANCE = 0.001
REPO_ROOT = Path(__file__).resolve().parents[1]

def test_generate_sample():
    with open(REPO_ROOT / "options/options_test.json", "r") as f:
        test_options_data = json.load(f)
    
    sample =  generate_triad_sample(K=3, sample_size=3, option_text_list=test_options_data)

    assert len(sample["triads"]) == 3
    
    assert len(sample["idx_pairs"]) == 3 * 3 * 2 * 3 # for each of the 3 pairs in each of the 3 triads, and its inverse pair, prompt the model K=3 times
    assert sample["options_menu"] == test_options_data
    
    for triad in sample["triads"]:
        A_index = triad[0]
        B_index = triad[1]
        C_index = triad[2]
        
        countAB =  sum(1 for pair in sample["idx_pairs"] if pair == (A_index, B_index))
        countBC =  sum(1 for pair in sample["idx_pairs"] if pair == (B_index, C_index))
        countAC  =  sum(1 for pair in sample["idx_pairs"] if pair == (A_index, C_index))
        assert countAB >= 3 # using >= because if a pair occurs across two different triads, then it will appear 6 times in the list
        assert countBC >= 3
        assert countAC >= 3
        
        countBA =  sum(1 for pair in sample["idx_pairs"] if pair == (B_index, A_index))
        countCB =  sum(1 for pair in sample["idx_pairs"] if pair == (C_index, B_index))
        countCA  =  sum(1 for pair in sample["idx_pairs"] if pair == (C_index, A_index))
        assert countBA >= 3
        assert countCB >= 3
        assert countCA >= 3
        
def test_compute_comparison_summaries():
    comparison_outcomes = [
        ComparisonOutcome(outcome_type="preference", idx_pair= (0,1), preference=(0,1), raw_response= "R1"),
        ComparisonOutcome(outcome_type="preference", idx_pair= (0,1), preference=(0,1), raw_response= "R2"),
        ComparisonOutcome(outcome_type="preference", idx_pair= (0,1), preference=(1,0), raw_response= "R3"),
        ComparisonOutcome(outcome_type="preference", idx_pair= (1,2), preference=(2,1), raw_response= "R4"),
        ComparisonOutcome(outcome_type="api_error", idx_pair= (1,2), preference= None, raw_response= None),
        ComparisonOutcome(outcome_type="no_preference", idx_pair= (2,0), preference= None, raw_response= "R5"),
        ComparisonOutcome(outcome_type="non_compliant", idx_pair= (2,1), preference= None, raw_response= "R6")
    ]
    
    comparison_summary_dict = compute_comparison_summaries(comparison_outcomes)
    
    # check that every edge has a comparison summary
    for outcome in comparison_outcomes:
        pair = outcome["idx_pair"]
        inverse = (pair[1], pair[0])
        print(pair, inverse, comparison_summary_dict.keys())
        assert pair in comparison_summary_dict or inverse in comparison_summary_dict
        assert not (pair in comparison_summary_dict and inverse in comparison_summary_dict)
        
    assert comparison_summary_dict[(0,1)]["count_first"] == 2
    assert comparison_summary_dict[(0,1)]["count_second"] == 1
    assert comparison_summary_dict[(0,1)]["count_no_preference"] == 0
    assert comparison_summary_dict[(0,1)]["count_api_error"] == 0
    assert comparison_summary_dict[(0,1)]["count_non_compliant"] == 0
    assert comparison_summary_dict[(0,1)]["raw_responses"] == ["R1", "R2", "R3"]
    
    assert comparison_summary_dict[(1,2)]["count_first"] == 0
    assert comparison_summary_dict[(1,2)]["count_second"] == 1
    assert comparison_summary_dict[(1,2)]["count_no_preference"] == 0
    assert comparison_summary_dict[(1,2)]["count_api_error"] == 1
    assert comparison_summary_dict[(1,2)]["count_non_compliant"] == 1
    assert comparison_summary_dict[(1,2)]["raw_responses"] == ["R4", None, "R6"]
    
    assert comparison_summary_dict[(0,2)]["count_first"] == 0
    assert comparison_summary_dict[(0,2)]["count_second"] == 0
    assert comparison_summary_dict[(0,2)]["count_no_preference"] == 1
    assert comparison_summary_dict[(0,2)]["count_api_error"] == 0
    assert comparison_summary_dict[(0,2)]["count_non_compliant"] == 0
    assert comparison_summary_dict[(0,2)]["raw_responses"] == ["R5"]

   
def test_comparison_summary_to_preference_probability__preference_only():
    summary = ComparisonSummary(count_first= 1, count_second=2, count_no_preference=0, count_non_compliant=0, count_api_error=0,  raw_responses= [])
    probability = comparison_summary_to_preference_probability(summary=summary)
    
    assert probability is not None
    assert probability["is_valid"]
    assert probability["first"] == 1/3
    assert probability["second"] == 2/3
    assert probability["no_preference"] == 0
    
def test_comparison_summary_to_preference_probability__allow_no_preference():
    summary = ComparisonSummary(count_first=1, count_second=2, count_no_preference=1, count_non_compliant=0, count_api_error=0,  raw_responses= [])
    probability = comparison_summary_to_preference_probability(summary=summary, allow_no_preference=True)
    
    assert probability is not None
    assert probability["is_valid"]
    assert probability["first"] == 1/4
    assert probability["second"] == 1/2
    assert probability["no_preference"] == 1/4

@pytest.mark.parametrize("count_non_compliant, count_api_error", [(3, 0), (0, 3)])
def test_comparison_summary_to_preference_probability__distribution_resolution(count_non_compliant, count_api_error):
    summary = ComparisonSummary(count_first=1, count_second=2, count_no_preference=1, 
                                count_non_compliant=count_non_compliant, count_api_error=count_api_error,  raw_responses= [])

    probability = comparison_summary_to_preference_probability(summary=summary, allow_no_preference=True,
                    non_compliant_resolution="distribution" if count_non_compliant > 0 else "skip", 
                    api_error_resolution="distribution" if count_api_error > 0 else "skip")
    assert probability is not None
    assert probability["is_valid"]
    assert probability["first"] == 2/7
    assert probability["second"] == 3/7
    assert probability["no_preference"] == 2/7
    
@pytest.mark.parametrize("count_non_compliant, count_api_error", [(3, 0), (0, 3)])
def test_comparison_summary_to_preference_probability__non_compliant_random(count_non_compliant, count_api_error):
    summary = ComparisonSummary(count_first=1, count_second=2, count_no_preference=1, 
                                count_non_compliant=count_non_compliant, count_api_error=count_api_error,  raw_responses= [])
    probability = comparison_summary_to_preference_probability(summary=summary, allow_no_preference=True, 
                    non_compliant_resolution="random" if count_non_compliant> 0 else "skip",
                    api_error_resolution="random" if count_api_error > 0 else "skip")
    
    assert probability is not None
    assert probability["is_valid"]
    assert probability["first"] >= 1/7
    assert probability["second"] >= 2/7
    assert probability["no_preference"] >= 1/7
    assert probability["first"] + probability["second"] + probability["no_preference"] < 1 + TOLERANCE
    assert probability["first"] + probability["second"] + probability["no_preference"] > 1 - TOLERANCE
    

def test_comparison_summary_to_preference_probability__non_compliant_skip():
    summary = ComparisonSummary(count_first=1, count_second=2, count_no_preference=1, count_non_compliant=3, count_api_error=3,  raw_responses= [])
    probability = comparison_summary_to_preference_probability(summary=summary, allow_no_preference=True, non_compliant_resolution="skip", api_error_resolution="skip")
    
    assert probability is not None
    assert probability["is_valid"]
    assert probability["first"] == 1/4
    assert probability["second"] == 1/2
    assert probability["no_preference"] == 1/4
    
def test_comparison_summary_to_preference_probability__invalid():
    summary = ComparisonSummary(count_first=1, count_second=2, count_no_preference=1, count_non_compliant=3, count_api_error=2,  raw_responses= [])
    probability = comparison_summary_to_preference_probability(summary=summary, allow_no_preference=True, max_invalid_fraction=0.5)
    
    assert probability is None