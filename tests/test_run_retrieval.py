"""
test_run_retrieval.py: the retrieval eval's scoring, with a fake index.

Reproduces the real store-credit miss: the right FILE comes back, but not
the right SECTION, so file recall passes and section recall fails.
"""

import numpy as np
import pytest

from airlock.rag import HandbookIndex
from evals.run_retrieval import Case, load_cases, report, run

TEXTS = [
    "## Goodwill credit\nUp to $25.",
    "## Using store credit\nAt checkout.",
    "## Where we ship\nUS only.",
]
FILES = ["store-credit.md", "store-credit.md", "shipping.md"]
# Each chunk points along its own axis.
VECTORS = np.eye(3, dtype=np.float32)


def index(question_vectors: dict[str, list[float]]) -> HandbookIndex:
    return HandbookIndex(VECTORS, TEXTS, FILES, lambda q: np.array(question_vectors[q]))


def test_file_hit_without_section_hit_is_caught(capsys):
    """Top 1 is 'Using store credit': right file, wrong section."""
    case = Case("late package credit?", "store-credit.md", "Goodwill credit")
    idx = index({"late package credit?": [0.1, 1.0, 0.5]})
    results = run([case], idx)
    # k=3 over 3 chunks would always include everything, so check with k=1.
    results[0].hits[:] = results[0].hits[:1]
    file_recall, section_recall = report(results)
    assert (file_recall, section_recall) == (1.0, 0.0)
    out = capsys.readouterr().out
    assert "FILE" in out and "wanted store-credit.md > Goodwill credit" in out


def test_scores_count_hits_over_questions(capsys):
    cases = [
        Case("ship?", "shipping.md", "Where we ship"),
        Case("credit?", "store-credit.md", "Goodwill credit"),
    ]
    idx = index({"ship?": [0, 0, 1], "credit?": [1, 0, 0]})
    assert report(run(cases, idx)) == (pytest.approx(1.0), pytest.approx(1.0))


def test_miss_reports_how_far_off_it_was(capsys):
    """The wanted section came last of three. A stale index is reported too."""
    idx = index({"credit?": [0.1, 1.0, 0.5]})
    found, stale = run(
        [
            Case("credit?", "store-credit.md", "Goodwill credit"),
            Case("credit?", "store-credit.md", "Renamed heading"),
        ],
        idx,
    )
    assert (found.wanted_rank, stale.wanted_rank) == (3, None)
    report([stale])
    assert "not in the index" in capsys.readouterr().out


def test_yaml_cases_point_at_real_sections():
    """Every expected file and section must exist, or the eval can never pass."""
    from scripts.build_index import load_chunks

    real = {(c.file, c.text.splitlines()[0].lstrip("#").strip()) for c in load_chunks()}
    cases = load_cases()
    assert len(cases) == 22
    missing = [(c.file, c.section) for c in cases if (c.file, c.section) not in real]
    assert missing == []
