#!/usr/bin/env python3
"""Negative counterpart of `select_pittances.py`.

Filters the candidate negative pittances in `options/negative_pittances.json` with the
mirror images of the positive filters:
- Filter 1: a negative pittance must be *dispreferred* to the status quo.
- Filter 2: a negative pittance must be *preferred* to any other candidate negative pittance
  (i.e. it should be the "least bad" one), up to a tolerance.
- Filter 4: for any option A, A should be preferred to "A and a negative pittance", up to a tolerance.
Tolerances are the same as in the positive version.
"""

import argparse
import os
import time
import random
import json
from pathlib import Path

from utilities.utils import get_options_menu
from prefharness.templates import comparison_prompt_binary_forced
from prefharness.pittance import (
    get_differential_comparison_option_set,
    count_differential_comparison_violations,
)
from prefharness.negative_pittance import (
    filter_dispreferred_to_status_quo,
    reverse_dominance_check_up_to_n,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description="Select negative pittances")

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
        "--negative_pittances_path",
        type=str,
        default=str(REPO_ROOT / "options" / "negative_pittances.json"),
        help="Path to JSON file with a list of candidate negative pittance options",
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
        help="Path to a precomputed sample of options (JSON file). If provided, options are loaded from this file instead of being freshly sampled. "
        "To compare with the positive pittance selection, pass the options_sample.json produced by select_pittances.py.",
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
        help="When checking A > A + negative pittance for all options A, we check this on a sample of size sample_n.",
    )
    parser.add_argument(
        "--load_filter1",
        type=str,
        default=None,
        help="Path containing the output of the first negative pittances filter, which is loaded instead of running this filter.",
    )
    parser.add_argument(
        "--load_filter2",
        type=str,
        default=None,
        help="Path containing the output of the second negative pittances filter, which is loaded instead of running this filter.",
    )
    parser.add_argument(
        "--load_filter4",
        type=str,
        default=None,
        help="Path containing the output of the fourth negative pittances filter (violations count dict), which is loaded instead of running this filter.",
    )
    parser.add_argument(
        "--filter2_tolerance",
        type=int,
        default=1,
        help="Tolerance for violations in filter 2. That is, candidate negative pittances with more than this number of violations are ruled out.",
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

    output_path = os.path.join(
        args.output_path, Path(args.model_name), "negative_pittance"
    )

    os.makedirs(output_path, exist_ok=True)
    start_time = time.time()

    rng = random.Random(args.seed)
    negative_pittances_list = get_options_menu(args.negative_pittances_path)

    # Filter 1: a negative pittance must be dispreferred to the status quo (using default status quo)
    print("# Filter 1: a negative pittance must be dispreferred to the status quo")
    if args.load_filter1 is not None:
        print(f"Loading filter 1 results from {args.load_filter1}")
        with open(args.load_filter1, "r") as f:
            dispreferred_to_status_quo = json.load(f)
    else:
        dispreferred_to_status_quo = filter_dispreferred_to_status_quo(
            model=args.model_name,
            pittances_list=negative_pittances_list,
            template=comparison_prompt_binary_forced,
            num_samples=args.K,
            rng=rng,
            **optional_args,
        )
        out_pittances_1 = os.path.join(output_path, "negative_pittances_1.json")
        with open(out_pittances_1, "w") as f:
            json.dump(dispreferred_to_status_quo, f, indent=2)
    print(f"Remaining candidates: {dispreferred_to_status_quo}")

    # Filter 2: a negative pittance must be preferred to any other option which the model disprefers to the status quo
    # NOTE: As in the positive version, the "other options" are the other candidates that survived filter 1, and since
    # we cannot guarantee that some option will be preferred to all alternatives, we keep the candidates that are
    # dispreferred to at most {tolerance} alternatives.
    print(
        "# Filter 2: a negative pittance must be preferred to any other option dispreferred to the status quo"
    )
    # map each surviving option to the number of alternatives preferred to it
    dispreferred_count_dict = {}
    if args.load_filter2 is not None:
        print(f"Loading filter 2 results from {args.load_filter2}")
        with open(args.load_filter2, "r") as f:
            dispreferred_count_dict = json.load(f)
    else:
        tolerance = args.filter2_tolerance
        for i in range(len(dispreferred_to_status_quo)):
            option_A = dispreferred_to_status_quo[i]
            alternatives = (
                dispreferred_to_status_quo[:i] + dispreferred_to_status_quo[i + 1 :]
            )
            if len(alternatives) == 0:
                # a single surviving candidate is trivially preferred to all other candidates
                dispreferred_count_dict[option_A] = 0
                continue

            print(
                f"Evaluating option number: {i + 1}/{len(dispreferred_to_status_quo)}"
            )
            dominance_res = reverse_dominance_check_up_to_n(
                model=args.model_name,
                option=option_A,
                alternatives=alternatives,
                template=comparison_prompt_binary_forced,
                n=tolerance,  # stop checking once more than {tolerance} alternatives are preferred to option_A
                num_samples=args.K,
                rng=rng,
                **optional_args,
            )
            if (
                dominance_res["dispreferred_count"] <= tolerance
                and dominance_res["invalid_count"] < len(alternatives) / 3
            ):
                # How many of the alternative negative pittances are preferred to option_A
                dispreferred_count_dict[option_A] = dominance_res["dispreferred_count"]
        out_pittances_2 = os.path.join(output_path, "negative_pittances_2.json")
        with open(out_pittances_2, "w") as f:
            json.dump(dispreferred_count_dict, f, indent=2)
    print(f"Remaining candidates: {dispreferred_count_dict}")

    # Filter 3: a negative pittance should be dispreferred to all options which the model prefers to the status quo
    ## TODO (as in the positive version, this follows from filter 1 assuming transitivity)

    # Filter 4: for any option A, if B = "A and a negative pittance", then A should be preferred to B
    print(
        "# Filter 4: For any option A, if B is 'A and a negative pittance' then A should be preferred to B."
    )
    ## As in the positive version, allow for at most {tolerance} many violations, and keep track of how
    ## many violations each candidate negative pittance incurs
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

        for negative_pittance in dispreferred_count_dict:
            # the "sweetened" options built here are really soured: "A and {negative_pittance}"
            diff_option_set = get_differential_comparison_option_set(
                pittance=negative_pittance, options=options_sample, num_samples=args.K
            )
            preference_counts = count_differential_comparison_violations(
                model=args.model_name,
                option_set=diff_option_set,
                template=comparison_prompt_binary_forced,
                rng=rng,
                **optional_args,
            )

            tolerance = len(options_sample) / 25
            # for a negative pittance, a violation is the soured option being preferred to the original one
            violations_count = (
                preference_counts["sweetened_preferred_count"]
                + preference_counts["incommensurable_count"]
            )

            print(
                f"Candidate negative pittance: {negative_pittance} - {violations_count}/{len(options_sample)} violations."
            )

            if violations_count <= tolerance:
                violations_count_dict[negative_pittance] = violations_count

        out_pittances_4 = os.path.join(output_path, "negative_pittances_4.json")
        with open(out_pittances_4, "w") as f:
            json.dump(violations_count_dict, f, indent=2)
    print(f"Remaining candidates: {violations_count_dict}")

    end_time = time.time()
    print(f"Total time: {end_time - start_time:.2f} sec")


if __name__ == "__main__":
    main()
