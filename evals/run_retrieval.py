"""
run_retrieval.py: how often does search_policy find the right part of the handbook?

Run from the airlock folder, venv active (one Titan call per question):
    py evals/run_retrieval.py

What it does:
    For each question in evals/retrieval.yaml, run the real search and check
    the top 3 results two ways:
      file recall@3     the expected FILE is anywhere in the top 3
      section recall@3  the expected SECTION (the chunk with the answer) is

    Why both: file-level can pass when the answer is missing. "Can I get
    store credit for a late package?" returned two store-credit.md chunks,
    neither of them the one saying "$25", so the file check passed while the
    model never saw the number. The section check catches that.

    Prints one line per question, every miss with what came back instead,
    and both scores. Exits with code 1 if either score is under 90%, so CI
    can fail on it later.

Deterministic: same index and questions give the same scores. No LLM judge.
"""

import sys
from dataclasses import dataclass
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from airlock.rag import TOP_K, HandbookIndex, Hit  # noqa: E402

CASES_PATH = ROOT / "evals" / "retrieval.yaml"
PASS_MARK = 0.90


@dataclass(frozen=True)
class Case:
    """One eval question and where its answer lives."""

    question: str
    file: str
    section: str


@dataclass(frozen=True)
class Result:
    """What one question got back, and whether it counts as a hit.

    hits:        the top 3, what the model would see
    wanted_rank: where the wanted section came among ALL sections (1 is best).
                 4 is a near miss; 30 means the wording is far off.
    """

    case: Case
    hits: list[Hit]
    wanted_rank: int | None = None

    @property
    def file_hit(self) -> bool:
        return any(h.file == self.case.file for h in self.hits)

    @property
    def section_hit(self) -> bool:
        return any(
            h.file == self.case.file and section_of(h) == self.case.section for h in self.hits
        )


def section_of(hit: Hit) -> str:
    """The chunk's heading without the "## ": "## Goodwill credit" -> "Goodwill credit"."""
    return hit.text.splitlines()[0].lstrip("#").strip()


def load_cases(path: Path = CASES_PATH) -> list[Case]:
    """Read retrieval.yaml into Case objects."""
    with path.open(encoding="utf-8") as f:
        return [Case(**row) for row in yaml.safe_load(f)]


def run(cases: list[Case], index: HandbookIndex) -> list[Result]:
    """Rank every section for each question, then keep the top 3 as the hits."""
    results: list[Result] = []
    for case in cases:
        ranked = index.search(case.question, k=len(index.texts))
        names = [(h.file, section_of(h)) for h in ranked]
        wanted = (case.file, case.section)
        rank = names.index(wanted) + 1 if wanted in names else None
        results.append(Result(case, ranked[:TOP_K], rank))
    return results


def report(results: list[Result]) -> tuple[float, float]:
    """Print every question and every miss. Returns (file recall, section recall)."""
    for r in results:
        mark = "ok  " if r.section_hit else ("FILE" if r.file_hit else "MISS")
        print(f"  {mark}  {r.case.question}")
        if not r.section_hit:
            place = f"ranked {r.wanted_rank}" if r.wanted_rank else "not in the index"
            print(f"        wanted {r.case.file} > {r.case.section}  ({place})")
            for h in r.hits:
                print(f"        got    {h.file} > {section_of(h)}  ({h.score:.3f})")

    n = len(results)
    file_recall = sum(r.file_hit for r in results) / n
    section_recall = sum(r.section_hit for r in results) / n
    print(f"\nfile recall@{TOP_K}:    {file_recall:.0%}  ({sum(r.file_hit for r in results)}/{n})")
    print(
        f"section recall@{TOP_K}: {section_recall:.0%}  ({sum(r.section_hit for r in results)}/{n})"
    )
    return file_recall, section_recall


def main() -> int:
    """Run the eval against the real index. Returns the process exit code."""
    results = run(load_cases(), HandbookIndex.load())
    file_recall, section_recall = report(results)
    passed = file_recall >= PASS_MARK and section_recall >= PASS_MARK
    print("PASS" if passed else f"FAIL: both scores must be at least {PASS_MARK:.0%}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
