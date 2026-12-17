"""
build_index.py: split the handbook into chunks, embed each one, and save
them all to data/index.npz.

Run from the airlock folder, venv active (calls Titan on Bedrock):
    py scripts/build_index.py

What it does:
    1. Chunk:  split each handbook/*.md file on its "## " headings, so each
               chunk is about one thing. Heading-only pieces are dropped.
    2. Embed:  send each chunk to Titan V2, prefixed with its page title.
    3. Store:  save three arrays with matching rows to data/index.npz:
                 vectors  (chunks x 1024) float32
                 texts    the chunk text, shown to the model as the result
                 files    the file each chunk came from, for citations

Run it again whenever the handbook changes. The output is gitignored: it's
rebuilt from the handbook, never edited by hand.
"""

import re
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# Running a file in scripts/ puts scripts/ (not the airlock folder) on Python's
# import path, so add the airlock folder by hand.
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from airlock.embeddings import embed, make_client  # noqa: E402

HANDBOOK_DIR = ROOT / "handbook"
INDEX_PATH = ROOT / "data" / "index.npz"

# Split right before every "## " line; the lookahead keeps each heading
# at the top of its own chunk.
SECTION_SPLIT = re.compile(r"(?m)^(?=## )")


@dataclass(frozen=True)
class Chunk:
    """One searchable piece of the handbook."""

    file: str  # "returns.md"
    title: str  # the file's "# " title, like "Returns"
    text: str  # the section, heading included


def _title(markdown: str, fallback: str) -> str:
    """The text of the file's first "# " line, or the file name if there isn't one."""
    match = re.search(r"(?m)^# (.+)$", markdown)
    return match.group(1).strip() if match else fallback


def _has_body(section: str) -> bool:
    """True if a section has any line that isn't a heading.

    The piece before the first "## " is often just "# Returns": a title
    with nothing under it. Embedding that would add a chunk that matches
    everything vaguely and answers nothing.
    """
    return any(line.strip() and not line.startswith("#") for line in section.splitlines())


def chunk_file(name: str, markdown: str) -> list[Chunk]:
    """Split one handbook file into chunks, one per "## " section."""
    title = _title(markdown, fallback=name)
    sections = [s.strip() for s in SECTION_SPLIT.split(markdown)]
    return [Chunk(file=name, title=title, text=s) for s in sections if s and _has_body(s)]


def load_chunks(handbook_dir: Path = HANDBOOK_DIR) -> list[Chunk]:
    """Every chunk from every .md file, in file-name order (so rebuilds match)."""
    chunks: list[Chunk] = []
    for path in sorted(handbook_dir.glob("*.md")):
        chunks.extend(chunk_file(path.name, path.read_text(encoding="utf-8")))
    return chunks


def embedding_input(chunk: Chunk) -> str:
    """What actually gets embedded: the page title, then the chunk.

    "## Larger refunds" alone doesn't say it's about refunds over $75 at
    Tidewater; "Refunds: ## Larger refunds ..." carries its page's topic
    with it. The model is later shown chunk.text, without the prefix.
    """
    return f"{chunk.title}: {chunk.text}"


def build(chunks: list[Chunk], embed_fn: Callable[[str], tuple[np.ndarray, int]], out: Path) -> int:
    """Embed every chunk and save the index. Returns total tokens used.

    embed_fn is passed in so tests can use fake vectors instead of Titan.
    """
    vectors, total_tokens = [], 0
    for i, chunk in enumerate(chunks, start=1):
        vector, tokens = embed_fn(embedding_input(chunk))
        vectors.append(vector)
        total_tokens += tokens
        print(f"  {i:3}/{len(chunks)}  {chunk.file:26} {chunk.text.splitlines()[0][:50]}")

    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out,
        vectors=np.stack(vectors),
        texts=np.array([c.text for c in chunks]),
        files=np.array([c.file for c in chunks]),
    )
    return total_tokens


def main() -> None:
    """Chunk the handbook, embed it with Titan, save, and report."""
    chunks = load_chunks()
    print(f"Embedding {len(chunks)} chunks from {HANDBOOK_DIR.name}/ with Titan V2...")
    client = make_client()
    tokens = build(chunks, lambda text: embed(text, client), INDEX_PATH)
    # Titan V2: $0.02 per million input tokens.
    cost = tokens * 0.02 / 1_000_000
    where = INDEX_PATH.relative_to(ROOT)
    print(f"\nSaved {where}: {len(chunks)} chunks, {tokens} tokens, ${cost:.6f}")


if __name__ == "__main__":
    main()
