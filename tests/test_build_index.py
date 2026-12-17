"""
test_build_index.py: chunking, the Titan request, and the saved index.

No AWS: Titan is replaced by a botocore Stubber (which still checks the
request matches Bedrock's real API) or by a fake embed function.
"""

import io
import json

import boto3
import numpy as np
from botocore.response import StreamingBody
from botocore.stub import Stubber

from airlock.embeddings import DIMENSIONS, EMBED_MODEL_ID, embed
from scripts.build_index import build, chunk_file, embedding_input, load_chunks

SAMPLE = """# Returns

## Return window
Most items: 30 days from delivery.

## Final sale
Clearance items can't be returned.
"""


def test_chunks_split_on_section_headings():
    chunks = chunk_file("returns.md", SAMPLE)
    assert [c.text.splitlines()[0] for c in chunks] == ["## Return window", "## Final sale"]
    assert all(c.title == "Returns" for c in chunks)


def test_title_only_piece_is_dropped_but_an_intro_is_kept():
    with_intro = "# Returns\n\nWe want you on the trail.\n\n## Window\n30 days.\n"
    texts = [c.text for c in chunk_file("r.md", with_intro)]
    assert texts == ["# Returns\n\nWe want you on the trail.", "## Window\n30 days."]


def test_embedding_input_carries_the_page_title():
    chunk = chunk_file("returns.md", SAMPLE)[0]
    assert embedding_input(chunk).startswith("Returns: ## Return window")


def test_real_handbook_chunks_are_one_topic_each():
    chunks = load_chunks()
    assert len({c.file for c in chunks}) == 12
    assert all(c.text.startswith("#") for c in chunks)
    # A chunk with two "## " headings would mean the split failed.
    assert all(c.text.count("\n## ") == 0 for c in chunks)


def test_embed_sends_titans_request_and_reads_the_vector():
    client = boto3.client(
        "bedrock-runtime", region_name="us-east-1", aws_access_key_id="x", aws_secret_access_key="x"
    )
    payload = json.dumps({"embedding": [0.6, 0.8], "inputTextTokenCount": 7}).encode()
    stub = Stubber(client)
    stub.add_response(
        "invoke_model",
        {
            "body": StreamingBody(io.BytesIO(payload), len(payload)),
            "contentType": "application/json",
        },
        {
            "modelId": EMBED_MODEL_ID,
            "body": json.dumps(
                {"inputText": "tent returns", "dimensions": DIMENSIONS, "normalize": True}
            ),
            "contentType": "application/json",
            "accept": "application/json",
        },
    )
    with stub:
        vector, tokens = embed("tent returns", client)
    assert vector.dtype == np.float32
    assert vector.tolist() == [np.float32(0.6), np.float32(0.8)]
    assert tokens == 7


def test_build_saves_matching_rows(tmp_path):
    chunks = chunk_file("returns.md", SAMPLE)
    fake = {0: np.array([1.0, 0.0], dtype=np.float32), 1: np.array([0.0, 1.0], dtype=np.float32)}
    calls = iter(range(len(chunks)))
    out = tmp_path / "index.npz"

    tokens = build(chunks, lambda _text: (fake[next(calls)], 5), out)

    data = np.load(out)
    assert tokens == 10
    assert data["vectors"].shape == (2, 2)
    assert list(data["files"]) == ["returns.md", "returns.md"]
    assert data["texts"][1].startswith("## Final sale")
