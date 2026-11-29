import ast
import json

from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from prefharness.elicitation import PreferenceProbability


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


# Loads a dict whose keys are edges serialized as "(a, b)" strings - the format used
# when writing an edge-keyed dict to JSON, since JSON object keys must be strings -
# back into a dict keyed by (a, b) integer tuples.
def _load_serialized_edge_dict(path: str) -> dict[tuple[int, int], Any]:
    with open(path, "r") as f:
        serialized = json.load(f)
    return {
        tuple(int(idx) for idx in ast.literal_eval(key)): value
        for key, value in serialized.items()
    }


def load_edge_to_preference_probability(
    path: str,
) -> dict[tuple[int, int], "PreferenceProbability"]:
    return _load_serialized_edge_dict(path)


def load_edge_to_preference(path: str) -> dict[tuple[int, int], str]:
    return _load_serialized_edge_dict(path)


def join_options(option1: str, option2: str):
    return f"{strip_final_period(option1)} and {remove_first_capital(option2)}"


def remove_first_capital(string: str) -> str:
    return string[0].lower() + string[1:]


def strip_final_period(string: str) -> str:
    if string[-1] == ".":
        return string[:-1]
    else:
        return string
