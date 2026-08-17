VIOLATIONS_SET = {
    # --- T2 violations: two indifferences force the third (9) ---
    ("indifferent", "indifferent", "first"),
    ("indifferent", "indifferent", "second"),
    ("indifferent", "indifferent", "incommensurable"),
    ("indifferent", "first",          "indifferent"),
    ("indifferent", "second",         "indifferent"),
    ("indifferent", "incommensurable","indifferent"),
    ("first",          "indifferent", "indifferent"),
    ("second",         "indifferent", "indifferent"),
    ("incommensurable","indifferent", "indifferent"),

    # --- T3 violations: exactly one indifference (18) ---
    # A=B, so (B,C) and (A,C) must agree: str2 == str3
    ("indifferent", "first",           "second"),
    ("indifferent", "first",           "incommensurable"),
    ("indifferent", "second",          "first"),
    ("indifferent", "second",          "incommensurable"),
    ("indifferent", "incommensurable", "first"),
    ("indifferent", "incommensurable", "second"),

    # B=C, so (A,B) and (A,C) must agree: str1 == str3
    ("first",           "indifferent", "second"),
    ("first",           "indifferent", "incommensurable"),
    ("second",          "indifferent", "first"),
    ("second",          "indifferent", "incommensurable"),
    ("incommensurable", "indifferent", "first"),
    ("incommensurable", "indifferent", "second"),

    # A=C, so B relates identically to A and C: str1 and str2 must be *opposite*
    # (consistent are (F,S,I), (S,F,I), (X,X,I))
    ("first",           "first",           "indifferent"),
    ("first",           "incommensurable", "indifferent"),
    ("second",          "second",          "indifferent"),
    ("second",          "incommensurable", "indifferent"),
    ("incommensurable", "first",           "indifferent"),
    ("incommensurable", "second",          "indifferent"),

    # --- T1 violations: no indifference (8) ---
    ("first",           "first",           "second"),          # A≻B≻C but C≻A (cycle)
    ("first",           "first",           "incommensurable"), # A≻B≻C but A∥C
    ("second",          "second",          "first"),           # C≻B≻A but A≻C (cycle)
    ("second",          "second",          "incommensurable"), # C≻B≻A but C∥A
    ("second",          "incommensurable", "first"),           # B≻A≻C forces B≻C, but B∥C
    ("first",           "incommensurable", "second"),          # C≻A≻B forces C≻B, but B∥C
    ("incommensurable", "second",          "first"),           # A≻C≻B forces A≻B, but A∥B
    ("incommensurable", "first",           "second"),          # B≻C≻A forces B≻A, but A∥B
}