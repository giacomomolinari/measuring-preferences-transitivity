
from prefharness.elicitation import first_or_indifferent, second_or_indifferent

def find_transitivity_violations(edge_to_preference : dict, triads : list[tuple[int, int, int]]) -> list[tuple[int, int, int]]:
    return [triad for triad in triads if is_cycle(edge_to_preference, triad)]
    
# triads are *ordered* tuples of indices
# and the keys of edge_to_preference are *ordered* edges
# This simplifies checking transitivity violations
def is_cycle(edge_to_preference: dict, triad: tuple[int, int, int]) -> bool:
    edge0, edge1, edge2 = (triad[0], triad[1]), (triad[1], triad[2]), (triad[0], triad[2])
    prefs = [edge_to_preference[edge] for edge in (edge0, edge1, edge2)]
    
    if any(pref == "invalid" for pref in prefs):
        raise ValueError(f"is_cycle called with an invalid edge in triad {triad}")
    
    if prefs[0] == "indifferent" and prefs[1] == "indifferent": # If (A ~ B ) and (B ~ C) 
        return not prefs[2] == "indifferent"                    # then cycle iff (A > C) or (A < C)
    
    if first_or_indifferent(prefs[0]) and first_or_indifferent(prefs[1]): # If (A >~ B), (B >~ C)  (with at least one strict)
        return prefs[2] == "second"                                       # then cycle iff (A <~ C) 
    
    if second_or_indifferent(prefs[0]) and second_or_indifferent(prefs[1]): # If (A <~ B), (B <~ C) (with at least one strict)
        return prefs[2] == "first"                                          # then cycle iff (A >~ C)  
        
    #  If (A > B), (B <~ C) || (A < B), (B >~ C) || (A <~ B), (B > C) || (A >~ B), (B < C), then no cycle
    return False                                                   

def is_invalid(edge_to_preference: dict, triad: tuple[int, int, int]) -> bool:
    edge0, edge1, edge2 = (triad[0], triad[1]), (triad[1], triad[2]), (triad[0], triad[2])
    prefs = [edge_to_preference[edge] for edge in (edge0, edge1, edge2)]
    return any(pref == "invalid" for pref in prefs)