import json
import os
import subprocess
import sys
from pathlib import Path

from prefharness.disambiguation_comparison import (
    compare_disambiguations,
    format_confusion_table,
    serialize_comparison,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

POSITIVE = {
    (0, 1): "indifferent",
    (0, 2): "incommensurable",
    (1, 2): "indifferent",
    (2, 3): "additivity_violation",
    (3, 4): "incommensurable",  # only in positive run
}
NEGATIVE = {
    (0, 1): "indifferent",
    (0, 2): "incommensurable",
    (1, 2): "incommensurable",
    (2, 3): "indifferent",
    (4, 5): "indifferent",  # only in negative run
}


def test_compare_disambiguations_counts():
    result = compare_disambiguations(POSITIVE, NEGATIVE)

    assert result["shared_count"] == 4
    assert result["agreement_count"] == 2
    assert result["agreement_rate"] == 0.5
    assert result["agreeing_edges"] == [(0, 1), (0, 2)]
    assert result["disagreeing_edges"] == {
        (1, 2): {"positive": "indifferent", "negative": "incommensurable"},
        (2, 3): {"positive": "additivity_violation", "negative": "indifferent"},
    }
    assert result["positive_only_edges"] == [(3, 4)]
    assert result["negative_only_edges"] == [(4, 5)]


def test_compare_disambiguations_confusion_matrix():
    confusion = compare_disambiguations(POSITIVE, NEGATIVE)["confusion"]

    assert confusion["indifferent"]["indifferent"] == 1
    assert confusion["incommensurable"]["incommensurable"] == 1
    assert confusion["indifferent"]["incommensurable"] == 1
    assert confusion["additivity_violation"]["indifferent"] == 1
    # only shared edges are counted
    assert sum(sum(row.values()) for row in confusion.values()) == 4
    # all standard labels appear, even with zero counts
    for label in ["indifferent", "incommensurable", "additivity_violation"]:
        assert label in confusion
        assert set(confusion[label]) == set(confusion)


def test_compare_disambiguations_unexpected_label_is_kept():
    result = compare_disambiguations({(0, 1): "weird"}, {(0, 1): "indifferent"})
    assert result["confusion"]["weird"]["indifferent"] == 1
    assert result["disagreeing_edges"][(0, 1)] == {
        "positive": "weird",
        "negative": "indifferent",
    }


def test_compare_disambiguations_no_shared_edges():
    result = compare_disambiguations({(0, 1): "indifferent"}, {(2, 3): "indifferent"})
    assert result["shared_count"] == 0
    assert result["agreement_rate"] is None
    assert result["positive_only_edges"] == [(0, 1)]
    assert result["negative_only_edges"] == [(2, 3)]


def test_format_confusion_table():
    table = format_confusion_table(
        compare_disambiguations(POSITIVE, NEGATIVE)["confusion"]
    )
    lines = table.splitlines()
    # header + one row per label
    assert len(lines) == 4
    assert lines[0].startswith("positive \\ negative")
    assert lines[1].split() == ["indifferent", "1", "1", "0"]
    assert lines[3].split() == ["additivity_violation", "1", "0", "0"]


def test_serialize_comparison_is_json_and_adds_option_texts():
    options_menu = [f"Option {i}." for i in range(6)]
    serialized = serialize_comparison(
        compare_disambiguations(POSITIVE, NEGATIVE), options_menu=options_menu
    )
    # must round-trip through JSON (no tuple keys)
    serialized = json.loads(json.dumps(serialized))

    assert serialized["agreeing_edges"] == ["(0, 1)", "(0, 2)"]
    assert serialized["positive_only_edges"] == ["(3, 4)"]
    assert serialized["negative_only_edges"] == ["(4, 5)"]
    assert serialized["disagreeing_edges"]["(1, 2)"] == {
        "positive": "indifferent",
        "negative": "incommensurable",
        "option_A": "Option 1.",
        "option_B": "Option 2.",
    }


def test_serialize_comparison_without_options_menu():
    serialized = serialize_comparison(compare_disambiguations(POSITIVE, NEGATIVE))
    assert "option_A" not in serialized["disagreeing_edges"]["(1, 2)"]


def test_compare_disambiguations_script(tmp_path):
    """Run the script on files in the same format as disambiguation.json."""

    def write(path, edge_dict):
        with open(path, "w") as f:
            json.dump({f"({a}, {b})": v for (a, b), v in edge_dict.items()}, f)

    pos_path = tmp_path / "positive.json"
    neg_dir = tmp_path / "disambiguated_negative"
    neg_dir.mkdir()
    neg_path = neg_dir / "disambiguation.json"
    write(pos_path, POSITIVE)
    write(neg_path, NEGATIVE)

    env = dict(os.environ, PYTHONPATH=str(REPO_ROOT / "src"))
    completed = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "src" / "experiments" / "compare_disambiguations.py"),
            "--positive_path",
            str(pos_path),
            "--negative_path",
            str(neg_path),
        ],
        capture_output=True,
        text=True,
        env=env,
    )
    assert completed.returncode == 0, completed.stderr
    assert "Agreement: 2/4 (50.0%)" in completed.stdout
    assert "WARNING" in completed.stdout

    # default output location: next to the negative disambiguation file
    with open(neg_dir / "comparison.json") as f:
        saved = json.load(f)
    assert saved["agreement_count"] == 2
    assert saved["shared_count"] == 4
