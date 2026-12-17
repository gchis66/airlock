"""
embeddings.py: turn text into a vector with Amazon Titan Text Embeddings V2.

What it does:
    embed(text) sends one piece of text to Titan V2 on Bedrock and returns
    its embedding as a numpy array of 1,024 floats, plus the token count.

Where it sits:
    Used twice, and that's why it's its own file:
      1. scripts/build_index.py embeds every handbook chunk, once, at build time.
      2. rag.py embeds each visitor question, at question time.
    Both MUST use the same model, the same number of dimensions and the same
    normalize setting. Vectors made with different settings point in
    unrelated directions, so every search would quietly return junk. One
    function used by both makes that mistake impossible.
"""

import json
from typing import Any

import boto3
import numpy as np

# A plain model ID, not a "us." inference profile: Titan V2 runs in the
# region you call, so the IAM policy needs only this one ARN.
EMBED_MODEL_ID = "amazon.titan-embed-text-v2:0"
REGION = "us-east-1"

# 1024 is Titan V2's default and its most precise size. 512 or 256 would
# make the index smaller, which doesn't matter at ~50 chunks.
DIMENSIONS = 1024


def make_client() -> Any:
    """A Bedrock runtime client. No keys in code: boto3 reads AWS_PROFILE
    locally and the Lambda's IAM role in the cloud."""
    return boto3.client("bedrock-runtime", region_name=REGION)


def embed(text: str, client: Any) -> tuple[np.ndarray, int]:
    """Embed one piece of text.

    text:   what to embed (a handbook chunk or a visitor question)
    client: a bedrock-runtime client (passed in so tests can use a stub)

    Returns (vector, tokens):
        vector  numpy array, shape (1024,), dtype float32, length 1
        tokens  how many input tokens Titan counted, for the cost estimate
    """
    response = client.invoke_model(
        modelId=EMBED_MODEL_ID,
        # Embeddings don't use Converse: the body is Titan's own JSON format.
        body=json.dumps({"inputText": text, "dimensions": DIMENSIONS, "normalize": True}),
        contentType="application/json",
        accept="application/json",
    )
    # The body is a stream: read it once, then parse the JSON inside.
    result = json.loads(response["body"].read())
    # float32 instead of numpy's default float64: half the size, and far more
    # precision than similarity scores need.
    vector = np.array(result["embedding"], dtype=np.float32)
    return vector, int(result["inputTextTokenCount"])
