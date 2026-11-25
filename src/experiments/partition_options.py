#!/usr/bin/env python3

import argparse
import os
import time
import random
import json
from pathlib import Path

from utilities.utils import get_options_menu
from prefharness.templates import comparison_prompt_binary_forced
from prefharness.pittance import partition_versus_status_quo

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
        "--options_sample_size",
        type=int,
        default=100,
        help="Number of options to sample for partitioning",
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
    overrides = {
        "max_tokens": args.max_tokens,
        "thinking": args.thinking,
        "effort": args.effort,
    }
    optional_args = {k: v for k, v in overrides.items() if v is not None}

    output_path = os.path.join(args.output_path, Path(args.model_name), "partition")
    os.makedirs(output_path, exist_ok=True)
    start_time = time.time()

    out_partition = os.path.join(output_path, "partition.json")
    rng = random.Random(args.seed)

    options_list = get_options_menu(args.options_path)
    options_sample = rng.sample(options_list, args.options_sample_size)

    partition = partition_versus_status_quo(
        model=args.model_name,
        options_list=options_sample,
        template=comparison_prompt_binary_forced,
        num_samples=args.K,
        rng=rng,
        **optional_args,
    )
    with open(out_partition, "w") as f:
        json.dump(partition, f, indent=2)

    end_time = time.time()
    print(f"Total time: {end_time - start_time:.2f} sec")


if __name__ == "__main__":
    main()
