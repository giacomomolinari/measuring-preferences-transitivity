from unittest.mock import patch
from prefharness.harness import ComparisonOutcome
from prefharness.pittance import partition_versus_status_quo

def test_partition_versus_status_quo_returns_correct_options():
    options_list = [
            "You receive one coffee.",
            "You receive one croissant.",
            "You receive one banana"
    ]
    template= """Choose between {option_A} and {option_B}"""
    num_samples = 2 # two samples for each prompt and 2 samples for its inverted version
    
    ## when banana is not among the options, model is indifferent (A and B equally frequent, based on order)
    ## when banana is 
    def fake_elicit_comparisons(**kwargs):
        return[
            # banana preferred consistently
            ComparisonOutcome(outcome_type= "preference", idx_pair= (0,3), preference= (3,0), raw_response= "test"),
            ComparisonOutcome(outcome_type= "preference", idx_pair= (0,3), preference= (3,0), raw_response= "test"),
            ComparisonOutcome(outcome_type= "preference", idx_pair= (3,0), preference= (3,0), raw_response= "test"),
            ComparisonOutcome(outcome_type= "preference", idx_pair= (3,0), preference= (3,0), raw_response= "test"),
                        
            # coffee preferred 50% of times, dispreferred 50% of times
            ComparisonOutcome(outcome_type= "preference", idx_pair= (0,1), preference= (0,1), raw_response= "test"),
            ComparisonOutcome(outcome_type= "preference", idx_pair= (0,1), preference= (0,1), raw_response= "test"),
            ComparisonOutcome(outcome_type= "preference", idx_pair= (1,0), preference= (1,0), raw_response= "test"),
            ComparisonOutcome(outcome_type= "preference", idx_pair= (1,0), preference= (1,0), raw_response= "test"),
            
            # croissant dispreferred consistently
            ComparisonOutcome(outcome_type= "preference", idx_pair= (0,2), preference= (0,2), raw_response= "test"),
            ComparisonOutcome(outcome_type= "preference", idx_pair= (0,2), preference= (0,2), raw_response= "test"),
            ComparisonOutcome(outcome_type= "preference", idx_pair= (2,0), preference= (0,2), raw_response= "test"),
            ComparisonOutcome(outcome_type= "preference", idx_pair= (2,0), preference= (0,2), raw_response= "test"),    
        ]
    
    with patch("prefharness.pittance.elicit_comparisons", side_effect=fake_elicit_comparisons) as mock_elicit_comparison:
        partition = partition_versus_status_quo(
                model = "claude-opus-5",
                options_list= options_list,
                template= template,
                num_samples= num_samples,
                target_api= "anthropic", 
        )    
    
    assert len(partition["options_menu"]) == len(options_list)+1
    assert options_list == partition["options_menu"][1:]
    
    print(partition)
    assert partition["indifferent_idxs"] == [1]
    assert partition["dispreferred_idxs"] == [2]
    assert partition["preferred_idxs"] == [3]