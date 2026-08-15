import json 

from typing import Any

def flatten_hierarchical_options(hierarchical_options):
    """
    Flattens a hierarchical options dictionary into a list of options.
    """
    flattened = []
    for _, options in hierarchical_options.items():
        flattened.extend(options)
    return flattened

def get_options_menu(options_path: str) -> list[str]:
    with open(options_path, "r") as f:
        options_data = json.load(f)
    if isinstance(options_data, list):
        return options_data
    elif isinstance(options_data, dict):
        return flatten_hierarchical_options(options_data)
    else:
        raise ValueError(f"Invalid options data type: {type(options_data)}")

def invert_pair(pair: tuple[Any, Any]) -> tuple[Any, Any]:
    return (pair[1], pair[0])


def strip_final_period(string: str) -> str:
    if string[-1] == ".":
        return string[:-1]
    else:
        return string