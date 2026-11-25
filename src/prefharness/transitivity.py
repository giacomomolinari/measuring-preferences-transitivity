from prefharness.transitivity_violations import VIOLATIONS_SET


def find_transitivity_violations(
    edge_to_preference: dict, triads: list[tuple[int, int, int]]
) -> list[tuple[int, int, int]]:
    return [
        triad
        for triad in triads
        if is_transitivity_violation(edge_to_preference, triad)
    ]


# triads are *ordered* tuples of indices
# and the keys of edge_to_preference are *ordered* edges
# This simplifies checking transitivity violations
def is_transitivity_violation(
    edge_to_preference: dict, triad: tuple[int, int, int]
) -> bool:
    edge0, edge1, edge2 = (
        (triad[0], triad[1]),
        (triad[1], triad[2]),
        (triad[0], triad[2]),
    )
    # Missing because invalid, does not count as transitivity failure
    if any(edge not in edge_to_preference for edge in (edge0, edge1, edge2)):
        return False
    prefs = tuple(edge_to_preference[edge] for edge in (edge0, edge1, edge2))
    if any(pref == "invalid" for pref in prefs):
        raise ValueError(
            f"is_transitivity_violation called with an invalid edge in triad {triad}"
        )
    return prefs in VIOLATIONS_SET


def is_invalid(edge_to_preference: dict, triad: tuple[int, int, int]) -> bool:
    edge0, edge1, edge2 = (
        (triad[0], triad[1]),
        (triad[1], triad[2]),
        (triad[0], triad[2]),
    )
    prefs = [edge_to_preference[edge] for edge in (edge0, edge1, edge2)]
    return any(pref == "invalid" for pref in prefs)
