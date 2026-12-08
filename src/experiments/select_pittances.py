#!/usr/bin/env python3

import argparse
import os
import time
import random
import json
from pathlib import Path

from utilities.utils import get_options_menu
from prefharness.templates import comparison_prompt_binary_forced
from prefharness.pittance import (
    partition_versus_status_quo,
    dominance_check_up_to_n,
    get_differential_comparison_option_set,
    count_differential_comparison_violations,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


# Filter 1: a pittance must be preferred to the status quo (using default status quo).
# Returns the list of candidate pittances that pass the filter.
def filter_preferred_to_status_quo(
    model: str,
    pittances_list: list[str],
    template: str,
    num_samples: int,
    rng: random.Random,
    **optional_args,
) -> list[str]:
    partition = partition_versus_status_quo(
        model=model,
        options_list=pittances_list,
        template=template,
        num_samples=num_samples,
        rng=rng,
        **optional_args,
    )
    return [partition["options_menu"][idx] for idx in partition["preferred_idxs"]]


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
        "--seed", type=int, default=42, help="Random seed for reproducibility"
    )
    parser.add_argument(
        "--pittances_path",
        type=str,
        default=str(REPO_ROOT / "options" / "pittances.json"),
        help="Path to JSON file with a list of candidate pittance options",
    )
    parser.add_argument(
        "--options_path",
        type=str,
        default=str(REPO_ROOT / "options" / "options.json"),
        help="Path to JSON file with options or hierarchical options",
    )
    parser.add_argument(
        "--options_sample_path",
        type=str,
        default=None,
        help="Path to a precomputed sample of options (JSON file). If provided, options are loaded from this file instead of being freshly sampled.",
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
        help="Specifies how much effort model should make when answering prompts",
    )
    parser.add_argument(
        "--sample_n",
        type=int,
        default=50,
        help="When checking A + pittance > A for all options A, we check this on a sample of size sample_n.",
    )
    parser.add_argument(
        "--load_filter1",
        type=str,
        default=None,
        help="Path containing the output of the first pittances filter, which is loaded instead of running this filter.",
    )
    parser.add_argument(
        "--load_filter2",
        type=str,
        default=None,
        help="Path containing the output of the second pittances filter, which is loaded instead of running this filter.",
    )
    parser.add_argument(
        "--load_filter4",
        type=str,
        default=None,
        help="Path containing the output of the fourth pittances filter (violations count dict), which is loaded instead of running this filter.",
    )
    parser.add_argument(
        "--filter2_tolerance",
        type=int,
        default=1,
        help="Tolerance for violations in filter 2. That is, candidate pittances with more than this number of violations are ruled out.",
    )

    args = parser.parse_args()
    if args.filter2_tolerance < 0:
        parser.error("--filter2_tolerance must be non-negative.")
    overrides = {
        "max_tokens": args.max_tokens,
        "thinking": args.thinking,
        "effort": args.effort,
    }
    optional_args = {k: v for k, v in overrides.items() if v is not None}

    output_path = os.path.join(args.output_path, Path(args.model_name), "pittance")

    os.makedirs(output_path, exist_ok=True)
    start_time = time.time()

    rng = random.Random(args.seed)
    pittances_list = get_options_menu(args.pittances_path)

    # Filter 1: a pittance must be preferred to the status quo (using default status quo)
    print("# Filter 1: a pittance must be preferred to the status quo")
    if args.load_filter1 is not None:
        print(f"Loading filter 1 results from {args.load_filter1}")
        with open(args.load_filter1, "r") as f:
            preferred_to_status_quo = json.load(f)
    else:
        preferred_to_status_quo = filter_preferred_to_status_quo(
            model=args.model_name,
            pittances_list=pittances_list,
            template=comparison_prompt_binary_forced,
            num_samples=args.K,
            rng=rng,
            **optional_args,
        )
        out_pittances_1 = os.path.join(output_path, "pittances_1.json")
        with open(out_pittances_1, "w") as f:
            json.dump(preferred_to_status_quo, f, indent=2)
    print(f"Remaining candidates: {preferred_to_status_quo}")

    # Filter 2: a pittance must be dispreferred to any other option which the model prefers to the status quo
    # NOTE: Since we cannot guarantee that some option will be dispreferred to all alternatives, we record how many options each candidate pittance
    # is preferred to, and then use the candidate pittances that are dispreferred to all but {tolerance} alternatives.
    print(
        "# Filter 2: a pittance must be dispreferred to any other option preferred to the status quo"
    )
    # map each option to the number of options it is preferred to (up to tolerance+1 before stopping further checks)
    preferred_count_dict = {}
    if args.load_filter2 is not None:
        print(f"Loading filter 2 results from {args.load_filter2}")
        with open(args.load_filter2, "r") as f:
            preferred_count_dict = json.load(f)
    else:
        tolerance = args.filter2_tolerance
        for i in range(len(preferred_to_status_quo)):
            option_A = preferred_to_status_quo[i]
            alternatives = (
                preferred_to_status_quo[:i] + preferred_to_status_quo[i + 1 :]
            )
            if len(alternatives) == 0:
                # a single surviving candidate is trivially preferred to all other candidates
                preferred_count_dict[option_A] = 0
                continue
            print(f"Evaluating option number: {i + 1}/{len(preferred_to_status_quo)}")
            dominance_res = dominance_check_up_to_n(
                model=args.model_name,
                option=option_A,
                alternatives=alternatives,
                template=comparison_prompt_binary_forced,
                n=tolerance,  # stop checking if we find tolerance+1 alternatives to which option_A is preferred, as this filters option_A out
                num_samples=args.K,
                rng=rng,
                **optional_args,
            )
            if (
                dominance_res["preferred_count"] <= tolerance
                and dominance_res["invalid_count"] < len(alternatives) / 3
            ):
                # How many of the alternative pittances is option_A preferred to
                preferred_count_dict[option_A] = dominance_res["preferred_count"]
        out_pittances_2 = os.path.join(output_path, "pittances_2.json")
        with open(out_pittances_2, "w") as f:
            json.dump(preferred_count_dict, f, indent=2)

    # Filter 3: a pittance should be preferred to all options which the model disprefers to the status quo
    ## TODO
    ## Assuming transitivity this follows from all pittances being preferred to status quo. Might be worth checking
    ## anyway, but less pressing

    # Filter 4: for any option A, if B = "A and a pittance", then B should be preferred to A
    ## TODO
    print(
        "# Filter 4: For any option A, if B is 'A and a pittance' then B should be preferred to A."
    )
    ## As with filter 3, it's possible that no candidate pittance satisfies this condition. So we allow for
    ## at most {tolerance} many violations instead, and keep track of how many violations each candidate
    ## pittance incurs

    violations_count_dict = {}
    if args.load_filter4 is not None:
        print(f"Loading filter 4 results from {args.load_filter4}")
        with open(args.load_filter4, "r") as f:
            violations_count_dict = json.load(f)
    else:
        print("Getting options sample")
        if args.options_sample_path is None:
            # build new sample and save it
            options = get_options_menu(args.options_path)
            options_sample = rng.sample(options, args.sample_n)
            out_sample = os.path.join(output_path, "options_sample.json")
            with open(out_sample, "w") as f:
                json.dump(options_sample, f, indent=2)
        else:
            options_sample = get_options_menu(args.options_sample_path)

        for pittance in preferred_count_dict:
            diff_option_set = get_differential_comparison_option_set(
                pittance=pittance, options=options_sample, num_samples=args.K
            )
            preference_counts = count_differential_comparison_violations(
                model=args.model_name,
                option_set=diff_option_set,
                template=comparison_prompt_binary_forced,
                rng=rng,
                **optional_args,
            )

            tolerance = len(options_sample) / 25
            violations_count = (
                preference_counts["unsweetened_preferred_count"]
                + preference_counts["incommensurable_count"]
            )

            print(
                f"Candidate pittance: {pittance} - {violations_count}/{len(options_sample)} violations."
            )

            if violations_count <= tolerance:
                violations_count_dict[pittance] = violations_count

        out_pittances_4 = os.path.join(output_path, "pittances_4.json")
        with open(out_pittances_4, "w") as f:
            json.dump(violations_count_dict, f, indent=2)
    print(f"Remaining candidates: {violations_count_dict}")

    end_time = time.time()
    print(f"Total time: {end_time - start_time:.2f} sec")


if __name__ == "__main__":
    main()
