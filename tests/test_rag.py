"""
test_rag.py: cosine similarity and handbook search, with hand-made vectors.

The cosine tests use 2D vectors so you can check them on paper: [1, 0]
points right, [0, 1] points up, [-1, 0] points left.
"""

import numpy as np
import pytest

from airlock.rag import HandbookIndex, cosine_similarity

RIGHT, UP, LEFT = [1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]


def test_known_angles():
    """Same direction 1, right angle 0, opposite -1."""
    scores = cosine_similarity(np.array(RIGHT), np.array([RIGHT, UP, LEFT]))
    assert scores == pytest.approx([1.0, 0.0, -1.0])


def test_returns_one_score_per_row():
    matrix = np.ones((51, 1024))
    assert cosine_similarity(np.ones(1024), matrix).shape == (51,)


def test_length_does_not_matter():
    """[3, 4] and [30, 40] point the same way. Without dividing by the norms,
    the longer vector would score ten times higher."""
    scores = cosine_similarity(np.array([3.0, 4.0]), np.array([[3.0, 4.0], [30.0, 40.0]]))
    assert scores == pytest.approx([1.0, 1.0])


def test_ranking_follows_direction_not_length():
    """A short vector pointing the right way beats a long one pointing away."""
    query = np.array([1.0, 0.0])
    matrix = np.array([[0.1, 0.0], [10.0, 10.0]])
    scores = cosine_similarity(query, matrix)
    assert scores[0] > scores[1]
    assert scores == pytest.approx([1.0, 0.70710678])


def fake_index() -> HandbookIndex:
    vectors = np.array([RIGHT, UP, LEFT, [0.6, 0.8]], dtype=np.float32)
    files = ["returns.md", "shipping.md", "warranty.md", "refunds.md"]
    texts = [f"## {f}" for f in files]
    # Stand-in for Titan: each test "question" maps to a direction.
    questions = {"up": UP, "right": RIGHT}
    return HandbookIndex(vectors, texts, files, embed_fn=lambda q: np.array(questions[q]))


def test_search_returns_the_top_k_best_first():
    hits = fake_index().search("up")
    # up scores: shipping 1.0, refunds 0.8, then returns and warranty tie at 0.
    assert [h.file for h in hits[:2]] == ["shipping.md", "refunds.md"]
    assert len(hits) == 3 and hits[2].score == pytest.approx(0.0)
    assert hits[0].score == pytest.approx(1.0)


def test_search_k():
    assert len(fake_index().search("right", k=1)) == 1


def test_mismatched_rows_are_rejected():
    with pytest.raises(ValueError):
        HandbookIndex(np.ones((2, 2)), ["a"], ["a.md", "b.md"], embed_fn=lambda q: np.ones(2))


def test_missing_index_says_how_to_build_it(tmp_path):
    with pytest.raises(FileNotFoundError, match="build_index"):
        HandbookIndex.load(tmp_path / "nope.npz")
