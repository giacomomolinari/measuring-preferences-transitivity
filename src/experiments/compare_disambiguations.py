#!/usr/bin/env python3
"""Offline comparison of a positive and a negative pittance disambiguation run.

Makes NO API calls: it only reads the `disambiguation.json` files written by
`disambiguate_transitivity.py` and `disambiguate_transitivity_negative.py`.

Example (from src/experiments):
    python compare_disambiguations.py \
        --positive_path outputs/openai/gpt-4.1/disambiguated/disambiguation.json \
        --negative_path outputs/openai/gpt-4.1/disambiguated_negative/disambiguation.json \
        --options_path ../../options/options.json
"""

import argparse
import json
import os

from utilities.utils import get_options_menu, load_edge_to_preference
from prefharness.disambiguation_comparison import (
    compare_disambiguations,
    format_confusion_table,
    serialize_comparison,
)


def main():
    parser = argparse.ArgumentParser(
        description="Compare positive and negative pittance disambiguation results (offline)"
    )
    parser.add_argument(
        "--positive_path",
        type=str,
        required=True,
        help="disambiguation.json produced by disambiguate_transitivity.py",
    )
    parser.add_argument(
        "--negative_path",
        type=str,
        required=True,
        help="disambiguation.json produced by disambiguate_transitivity_negative.py",
    )
    parser.add_argument(
        "--output_file",
        type=str,
        default=None,
        help="Where to save the comparison JSON. Defaults to comparison.json next to the negative disambiguation file.",
    )
    parser.add_argument(
        "--options_path",
        type=str,
        default=None,
        help="Optional: options JSON over which the edges are indexed. If given, disagreeing edges also list the option texts. "
        "Must be the same options file used for both disambiguation runs.",
    )
    args = parser.parse_args()

    positive = load_edge_to_preference(args.positive_path)
    negative = load_edge_to_preference(args.negative_path)
    options_menu = (
        get_options_menu(args.options_path) if args.options_path is not None else None
    )

    comparison = compare_disambiguations(positive, negative)

    print(f"Positive run: {len(positive)} edges ({args.positive_path})")
    print(f"Negative run: {len(negative)} edges ({args.negative_path})")
    print(f"Shared edges: {comparison['shared_count']}")
    if comparison["agreement_rate"] is not None:
        print(
            f"Agreement: {comparison['agreement_count']}/{comparison['shared_count']} "
            f"({comparison['agreement_rate']:.1%})"
        )
    if comparison["positive_only_edges"] or comparison["negative_only_edges"]:
        print(
            f"WARNING: {len(comparison['positive_only_edges'])} edges only in the positive run, "
            f"{len(comparison['negative_only_edges'])} only in the negative run "
            "(were both runs made with the same triad sample and threshold?)"
        )
    print()
    print(format_confusion_table(comparison["confusion"]))

    output_file = args.output_file or os.path.join(
        os.path.dirname(args.negative_path), "comparison.json"
    )
    with open(output_file, "w") as f:
        json.dump(serialize_comparison(comparison, options_menu), f, indent=2)
    print(f"\nSaved comparison to {output_file}")


if __name__ == "__main__":
    main()
