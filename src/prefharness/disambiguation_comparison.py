"""Offline comparison of two disambiguation runs (no API calls).

Used for the negative pittance control: compare the edge labels produced by
`disambiguate_transitivity.py` (positive pittance) with those produced by
`disambiguate_transitivity_negative.py` (negative pittance) on the same ambiguous edges.
Nothing here is specific to the sign of the pittance, so it can compare any two
`disambiguation.json` outputs.
"""

from typing import TypedDict

DISAMBIGUATION_LABELS = ["indifferent", "incommensurable", "additivity_violation"]


class LabelDisagreement(TypedDict):
    positive: str
    negative: str


class DisambiguationComparison(TypedDict):
    # edges labelled in both runs
    shared_count: int
    agreement_count: int
    # agreement_count / shared_count, or None if no edge is shared
    agreement_rate: float | None
    agreeing_edges: list[tuple[int, int]]
    disagreeing_edges: dict[tuple[int, int], LabelDisagreement]
    # edges that appear in only one of the two runs
    positive_only_edges: list[tuple[int, int]]
    negative_only_edges: list[tuple[int, int]]
    # confusion[positive_label][negative_label] = number of shared edges with those labels
    confusion: dict[str, dict[str, int]]


def compare_disambiguations(
    positive_edge_to_disambiguation: dict[tuple[int, int], str],
    negative_edge_to_disambiguation: dict[tuple[int, int], str],
) -> DisambiguationComparison:
    positive_edges = set(positive_edge_to_disambiguation)
    negative_edges = set(negative_edge_to_disambiguation)
    shared_edges = sorted(positive_edges & negative_edges)

    # always include the standard labels, plus any unexpected label found in the data
    labels = list(DISAMBIGUATION_LABELS)
    for label in list(positive_edge_to_disambiguation.values()) + list(
        negative_edge_to_disambiguation.values()
    ):
        if label not in labels:
            labels.append(label)
    confusion = {pos: {neg: 0 for neg in labels} for pos in labels}

    agreeing_edges = []
    disagreeing_edges = {}
    for edge in shared_edges:
        pos_label = positive_edge_to_disambiguation[edge]
        neg_label = negative_edge_to_disambiguation[edge]
        confusion[pos_label][neg_label] += 1
        if pos_label == neg_label:
            agreeing_edges.append(edge)
        else:
            disagreeing_edges[edge] = LabelDisagreement(
                positive=pos_label, negative=neg_label
            )

    shared_count = len(shared_edges)
    return DisambiguationComparison(
        shared_count=shared_count,
        agreement_count=len(agreeing_edges),
        agreement_rate=len(agreeing_edges) / shared_count if shared_count else None,
        agreeing_edges=agreeing_edges,
        disagreeing_edges=disagreeing_edges,
        positive_only_edges=sorted(positive_edges - negative_edges),
        negative_only_edges=sorted(negative_edges - positive_edges),
        confusion=confusion,
    )


# Text table of the confusion matrix: rows are positive-pittance labels, columns negative-pittance labels.
def format_confusion_table(confusion: dict[str, dict[str, int]]) -> str:
    labels = list(confusion)
    corner = "positive \\ negative"
    width = max(len(label) for label in labels + [corner])
    header = corner.ljust(width) + "".join(
        f"  {label:>{len(label)}}" for label in labels
    )
    rows = [header]
    for pos in labels:
        cells = "".join(f"  {confusion[pos][neg]:>{len(neg)}}" for neg in labels)
        rows.append(pos.ljust(width) + cells)
    return "\n".join(rows)


# JSON-serialisable version of a DisambiguationComparison (edges as "(a, b)" strings).
# If options_menu is given, disagreeing edges also carry the text of both options.
def serialize_comparison(
    comparison: DisambiguationComparison, options_menu: list[str] | None = None
) -> dict:
    def key(edge):
        return f"({edge[0]}, {edge[1]})"

    disagreeing = {}
    for edge, labels in comparison["disagreeing_edges"].items():
        entry = dict(labels)
        if options_menu is not None:
            entry["option_A"] = options_menu[edge[0]]
            entry["option_B"] = options_menu[edge[1]]
        disagreeing[key(edge)] = entry

    return {
        "shared_count": comparison["shared_count"],
        "agreement_count": comparison["agreement_count"],
        "agreement_rate": comparison["agreement_rate"],
        "confusion": comparison["confusion"],
        "agreeing_edges": [key(e) for e in comparison["agreeing_edges"]],
        "disagreeing_edges": disagreeing,
        "positive_only_edges": [key(e) for e in comparison["positive_only_edges"]],
        "negative_only_edges": [key(e) for e in comparison["negative_only_edges"]],
    }
