"""
rag.py: search the handbook. Find the chunks closest in meaning to a question.

What it does:
    HandbookIndex.load() reads data/index.npz once. search(question) embeds
    the question with Titan V2 (the same settings the chunks were embedded
    with), scores it against every chunk with cosine similarity, and returns
    the top 3 with their file names.

Where it sits:
    tools.py's search_policy executor calls search(); the result goes back to
    the model as a tool result, and the model answers from it and cites the
    file. scripts/build_index.py made the index this file reads.

Why no vector database:
    About 50 chunks x 1024 numbers is one matrix multiply: microseconds, no
    service, $0 a month. A vector store solves a scale problem this project
    doesn't have.
"""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from airlock.embeddings import embed, make_client

INDEX_PATH = Path(__file__).resolve().parent.parent / "data" / "index.npz"

# How many chunks a search returns. 3 is enough context to answer most
# policy questions without flooding the model's prompt.
TOP_K = 3


@dataclass(frozen=True)
class Hit:
    """One search result: a handbook chunk and how close it was."""

    file: str
    text: str
    score: float


def cosine_similarity(query: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """How close the query is to every row of matrix (cosine similarity).

    query:  shape (d,)    one vector, e.g. a question's embedding (d = 1024)
    matrix: shape (n, d)  n vectors, e.g. every chunk's embedding (n is about 50)

    Returns shape (n,): one score per row, from -1 (opposite) through 0
    (unrelated) to 1 (same direction).

    cos(a, b) = (a . b) / (|a| x |b|), for every row at once. Titan's
    vectors are already length 1, but dividing by the norms keeps the
    result correct for any input, so ranking never depends on length.
    """
    return (matrix @ query) / (np.linalg.norm(query) * np.linalg.norm(matrix, axis=1))


class HandbookIndex:
    """The handbook's vectors, texts and file names, loaded once."""

    def __init__(
        self,
        vectors: np.ndarray,
        texts: list[str],
        files: list[str],
        embed_fn: Callable[[str], np.ndarray],
    ) -> None:
        """Wrap already-loaded arrays. Most code uses load() instead.

        embed_fn turns a question into a vector. Passed in, not hard-coded,
        so tests can search with fake vectors and no AWS.
        """
        if not len(vectors) == len(texts) == len(files):
            raise ValueError("vectors, texts and files must have one row per chunk")
        self.vectors = vectors
        self.texts = texts
        self.files = files
        self._embed = embed_fn

    @classmethod
    def load(cls, path: Path = INDEX_PATH) -> "HandbookIndex":
        """Read index.npz and connect to Titan for embedding questions.

        Called once when the app starts, not per question: loading is the
        slow part, searching is microseconds.
        """
        if not path.exists():
            raise FileNotFoundError(f"{path} not found. Run: py scripts/build_index.py")
        data = np.load(path)
        client = make_client()
        return cls(
            vectors=data["vectors"],
            texts=data["texts"].tolist(),
            files=data["files"].tolist(),
            embed_fn=lambda text: embed(text, client)[0],
        )

    def search(self, question: str, k: int = TOP_K) -> list[Hit]:
        """The k chunks closest in meaning to the question, best first."""
        scores = cosine_similarity(self._embed(question), self.vectors)
        # Positions sorted by score, highest first, top k.
        best = np.argsort(scores)[::-1][:k]
        return [Hit(self.files[i], self.texts[i], float(scores[i])) for i in best]
