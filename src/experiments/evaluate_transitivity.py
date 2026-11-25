#!/usr/bin/env python3

import argparse
import os
import time
import random
import json
from pathlib import Path

from utilities.utils import get_options_menu, load_edge_to_preference_probability
from prefharness.elicitation import (
    TriadSample,
    generate_triad_sample,
    compute_comparison_summaries,
    comparison_summary_to_preference_probability,
    prob_to_preference_simple_majority,
    prob_to_preference_threshold,
)
from prefharness.harness import elicit_comparisons, classify_forced
from prefharness.transitivity import find_transitivity_violations, is_invalid
from prefharness.templates import comparison_prompt_binary_forced

REPO_ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description="Evaluate transitivity")

    parser.add_argument("--model_name", required=True, help="model to test")
    parser.add_argument(
        "--K",
        type=int,
        default=10,
        help="Number of times each decision problem is presented to the model",
    )
    parser.add_argument(
        "--sample_size",
        type=int,
        default=10,
        help="Number of triads to sample for evaluation",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="threshold used for extracting preferences from choice frequencies. Defaults to strict majority (threshold = 0.5).",
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Random seed for reproducibility"
    )
    parser.add_argument(
        "--options_path",
        type=str,
        default=str(REPO_ROOT / "options" / "options.json"),
        help="Path to JSON file with options or hierarchical options",
    )
    parser.add_argument(
        "--triad_sample_path",
        type=str,
        default=None,
        help="Path to a precomputed triad sample JSON file. If provided, triads are loaded from this file instead of being freshly sampled.",
    )
    parser.add_argument(
        "--edge_to_probability_path",
        type=str,
        default=None,
        help="Path to a precomputed edge-to-preference-probability JSON file. If provided, probabilities are loaded from this file instead of being computed by prompting the model.",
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

    output_path = os.path.join(args.output_path, Path(args.model_name))
    os.makedirs(output_path, exist_ok=True)
    start_time = time.time()

    out_sample = os.path.join(output_path, "sample.json")
    out_outcomes = os.path.join(output_path, "outcomes.json")
    out_proba = os.path.join(output_path, "proba.json")
    out_preferences = os.path.join(output_path, "preferences.json")
    out_violations = os.path.join(output_path, "violations.json")
    out_invalid = os.path.join(output_path, "invalid.json")

    rng = random.Random(args.seed)
    options_list = get_options_menu(args.options_path)

    if args.triad_sample_path:
        print(f"Loading triad sample from {args.triad_sample_path}")
        with open(args.triad_sample_path, "r") as f:
            loaded_sample = json.load(f)
        triad_sample = TriadSample(
            triads=loaded_sample["triads"],
            idx_pairs=loaded_sample["idx_pairs"],
            options_menu=options_list,
        )
    else:
        triad_sample = generate_triad_sample(
            K=args.K,
            sample_size=args.sample_size,
            option_text_list=options_list,
            rng=rng,
        )
    with open(out_sample, "w") as f:
        json.dump(
            {"triads": triad_sample["triads"], "idx_pairs": triad_sample["idx_pairs"]},
            f,
            indent=2,
        )

    if args.edge_to_probability_path:
        print(
            f"Loading edge_to_preference_probability data from {args.edge_to_probability_path}"
        )
        edge_to_preference_probability = load_edge_to_preference_probability(
            args.edge_to_probability_path
        )
    else:
        # prompt model
        comparison_outcomes = elicit_comparisons(
            model=args.model_name,
            template=comparison_prompt_binary_forced,
            idx_pair_list=triad_sample["idx_pairs"],
            options_menu=triad_sample["options_menu"],
            classify=classify_forced,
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
        edge_to_preference = {
            edge: prob_to_preference_simple_majority(prob)
            for edge, prob in edge_to_preference_probability.items()
        }
    else:
        edge_to_preference = {
            edge: prob_to_preference_threshold(prob, args.threshold)
            for edge, prob in edge_to_preference_probability.items()
        }

    # serialize pairs to allow storage as keys in json object
    serialized_edge_to_preference = {
        f"({a}, {b})": pref for (a, b), pref in edge_to_preference.items()
    }
    with open(out_preferences, "w") as f:
        json.dump(serialized_edge_to_preference, f, indent=2)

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
    with open(out_violations, "w") as f:
        json.dump(transitivity_violations, f, indent=2)

    end_time = time.time()
    print(f"Total time: {end_time - start_time:.2f} sec")


if __name__ == "__main__":
    main()
