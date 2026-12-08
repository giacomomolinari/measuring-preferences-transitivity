#!/usr/bin/env python3
"""Negative counterpart of `disambiguate_transitivity.py` (negative pittance control).

Runs the same comparisons as the positive version, but souring options with a negative
pittance -P instead of sweetening them with a pittance P. For an ambiguous edge (A, B):
- B > A & -P and A > B & -P  => indifferent
- A & -P > B and B & -P > A  => additivity_violation (original preference left unchanged)
- otherwise                  => incommensurable
Outputs are written to `<output_path>/<model>/disambiguated_negative/`.
"""

import argparse
import os
import time
import random
import json
from pathlib import Path

from utilities.utils import (
    get_options_menu,
    load_edge_to_preference_probability,
    load_edge_to_preference,
)
from prefharness.elicitation import (
    compute_comparison_summaries,
    comparison_summary_to_preference_probability,
    prob_to_preference_simple_majority,
    prob_to_preference_threshold,
)
from prefharness.harness import elicit_comparisons, classify_forced
from prefharness.transitivity import find_transitivity_violations
from prefharness.templates import comparison_prompt_binary_forced
from prefharness.pittance import (
    select_ambiguous_edges,
    generate_pittance_disambiguation_option_set,
)
from prefharness.negative_pittance import resolve_ambiguity_negative

REPO_ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(
        description="Disambiguate ambiguous edges using a negative pittance"
    )

    parser.add_argument("--model_name", required=True, help="model to test")
    parser.add_argument(
        "--triad_sample_path",
        type=str,
        required=True,
        help="Path to JSON file containing a precomputed triad sample",
    )
    parser.add_argument(
        "--edge_to_probability_path",
        type=str,
        required=True,
        help="Path to JSON file containing a precomputed mapping from edges to preference probabilities.",
    )
    parser.add_argument(
        "--edge_to_preference_path",
        type=str,
        required=True,
        help="Path to JSON file containing the precomputed mapping from edges (over the original triad sample) to preferences, to be updated with the disambiguation results.",
    )
    parser.add_argument(
        "--negative_pittance",
        type=str,
        required=True,
        help="Negative pittance used to sour options, e.g. one selected by select_negative_pittances.py",
    )
    parser.add_argument(
        "--options_path",
        type=str,
        default=str(REPO_ROOT / "options" / "options.json"),
        help="Path to JSON file with the options or hierarchical options over which the provided edges are indexed",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="threshold used for extracting preferences from choice frequencies. Defaults to strict majority (threshold = 0.5).",
    )
    parser.add_argument(
        "--K",
        type=int,
        default=10,
        help="Number of times each decision problem is presented to the model",
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Random seed for reproducibility"
    )
    parser.add_argument(
        "--output_path", default="outputs", help="Directory to save output (JSON etc.)"
    )
    parser.add_argument(
        "--max_tokens",
        type=int,
        default=None,
        help="Maximum number of tokens for each request",
    )
    parser.add_argument(
        "--thinking",
        type=bool,
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Switches model thinking/reasoning on or off. Setting thinking=False overrides effort values.",
    )
    parser.add_argument(
        "--effort",
        type=str,
        choices=["low", "medium", "high", None],
        default=None,
        help="Specifies how much effort model should make when ansering prompts",
    )

    args = parser.parse_args()
    if args.threshold < 0.5 or args.threshold > 1:
        raise ValueError("threshold parameter must be between 0.5 and 1 (inclusive)")
    overrides = {
        "max_tokens": args.max_tokens,
        "thinking": args.thinking,
        "effort": args.effort,
    }
    optional_args = {k: v for k, v in overrides.items() if v is not None}

    output_path = os.path.join(
        args.output_path, Path(args.model_name), "disambiguated_negative"
    )
    os.makedirs(output_path, exist_ok=True)
    start_time = time.time()

    # outputs of the disambiguation process
    out_outcomes = os.path.join(output_path, "outcomes.json")
    out_proba = os.path.join(output_path, "proba.json")
    out_preferences = os.path.join(output_path, "preferences.json")
    out_disambiguation = os.path.join(output_path, "disambiguation.json")

    # output of the transitivity violation check performed after the preferences have been disambiguated
    out_disambiguated_violations = os.path.join(
        output_path, "disambiguated_violations.json"
    )
    out_invalid = os.path.join(output_path, "invalid.json")

    options_list = get_options_menu(args.options_path)
    rng = random.Random(args.seed)

    print(f"Loading triad sample from {args.triad_sample_path}")
    with open(args.triad_sample_path, "r") as f:
        triad_sample = json.load(f)

    print(
        f"Loading edge_to_preference_probability data from {args.edge_to_probability_path}"
    )
    edge_to_preference_prob = load_edge_to_preference_probability(
        args.edge_to_probability_path
    )

    print(f"Loading edge_to_preference data from {args.edge_to_preference_path}")
    edge_to_preference = load_edge_to_preference(args.edge_to_preference_path)

    # construct set of ambiguous edges
    ambiguous_edges = select_ambiguous_edges(
        edge_to_preference_prob=edge_to_preference_prob, threshold=args.threshold
    )

    if len(ambiguous_edges) == 0:
        print("No ambiguous edges, skipping.")
        end_time = time.time()
        print(f"Total time: {end_time - start_time:.2f} sec")
        return

    # generate option set for disambiguation
    disambiguation_option_set = generate_pittance_disambiguation_option_set(
        idx_pairs=ambiguous_edges,
        options_menu=options_list,
        pittance=args.negative_pittance,  # options are soured, not sweetened
        num_samples=args.K,
    )

    # prompt model
    comparison_outcomes = elicit_comparisons(
        model=args.model_name,
        template=comparison_prompt_binary_forced,
        idx_pair_list=disambiguation_option_set["idx_pairs"],
        options_menu=disambiguation_option_set["options_menu"],
        classify=classify_forced,  # includes soured options
        **optional_args,
    )
    with open(out_outcomes, "w") as f:
        json.dump(comparison_outcomes, f, indent=2)

    # Summarize outcomes
    edge_to_comparison_summary = compute_comparison_summaries(
        comparison_outcomes=comparison_outcomes
    )

    # Compute empirical probability
    edge_to_preference_probability = {
        edge: comparison_summary_to_preference_probability(summary=summary, rng=rng)
        for edge, summary in edge_to_comparison_summary.items()
    }
    # serialize pairs to allow storage as keys in json object
    serialized_edge_to_preference_probability = {
        f"({a}, {b})": prob for (a, b), prob in edge_to_preference_probability.items()
    }
    with open(out_proba, "w") as f:
        json.dump(serialized_edge_to_preference_probability, f, indent=2)

    if args.threshold == 0.5:
        soured_edge_to_preference = {
            edge: prob_to_preference_simple_majority(prob)
            for edge, prob in edge_to_preference_probability.items()
        }
    else:
        soured_edge_to_preference = {
            edge: prob_to_preference_threshold(prob, args.threshold)
            for edge, prob in edge_to_preference_probability.items()
        }

    # serialize pairs to allow storage as keys in json object
    serialized_edge_to_preference = {
        f"({a}, {b})": pref for (a, b), pref in soured_edge_to_preference.items()
    }
    with open(out_preferences, "w") as f:
        json.dump(serialized_edge_to_preference, f, indent=2)

    # disambiguate the options using the preferences elicited above
    edge_to_disambiguation = resolve_ambiguity_negative(
        ambiguous_edges=ambiguous_edges,
        original_menu_length=len(options_list),
        soured_edge_to_preference=soured_edge_to_preference,
    )
    serialized_edge_to_disambiguation = {
        f"({a}, {b})": pref for (a, b), pref in edge_to_disambiguation.items()
    }
    with open(out_disambiguation, "w") as f:
        json.dump(serialized_edge_to_disambiguation, f, indent=2)

    # update the *original* edge_to_preference (over the original triad sample) with the
    # disambiguation results, so the transitivity check below reflects the disambiguated preferences
    for edge, disambiguation in edge_to_disambiguation.items():
        if disambiguation == "indifferent" or disambiguation == "incommensurable":
            edge_to_preference[edge] = disambiguation
        # in case of apparent additivity violation, leave the original preference unchanged
        # these cases will have to be dealt with separately

    # remove and store invalid edges
    invalid_edges = [
        edge
        for edge, preference in edge_to_preference.items()
        if preference == "invalid"
    ]
    for edge in invalid_edges:
        del edge_to_preference[edge]
    with open(out_invalid, "w") as f:
        json.dump(invalid_edges, f, indent=2)

    # find transitivity violations
    transitivity_violations = find_transitivity_violations(
        edge_to_preference=edge_to_preference, triads=triad_sample["triads"]
    )
    with open(out_disambiguated_violations, "w") as f:
        json.dump(transitivity_violations, f, indent=2)

    end_time = time.time()
    print(f"Total time: {end_time - start_time:.2f} sec")


if __name__ == "__main__":
    main()
