"""
smoke_test.py: does a newly released version work at all, on real AWS?

What it does:
    Calls one alias of the Lambda function directly, before visitors can reach
    it, and checks four things:

        /health       the image starts and the app loads
        /scoreboard   the role can read DynamoDB
        /session      the role can read the off switch and save a session
        /chat         Haiku and Titan answer, and the reply is right

Where it sits:
    The pipeline runs it on "staging", between releasing a version and moving
    "live" to it. The evals already tested how the agent behaves. This tests
    what they can't see: the image, the role and the settings.

If Tide is off duty:
    The app refuses /session, so the last two checks can't run. That counts as
    a pass and is printed, because being switched off isn't a broken release.

It needs only boto3, so the deploy job doesn't install the whole app.

    python scripts/smoke_test.py staging
"""

import json
import sys
import time
from typing import Any

import boto3
from botocore.config import Config

FUNCTION = "airlock"
QUESTION = "What's the return window for tents?"
ANSWER = "30"  # days, from handbook/returns.md


class Failed(Exception):
    """A check didn't pass. The text says which one and why."""


def call(client: Any, alias: str, method: str, path: str, body: Any = None) -> tuple[int, str]:
    """Send one web request to the function. Returns (status, body).

    The event has the shape API Gateway sends, so the same path is tested.
    The answer is the status as JSON, eight zero bytes, then the body: that's
    how a streaming function sends its status ahead of its text.
    """
    event = {
        "resource": "/{proxy+}",
        "path": path,
        "httpMethod": method,
        "headers": {"Content-Type": "application/json", "Host": "smoke.test"},
        "multiValueHeaders": {"Content-Type": ["application/json"], "Host": ["smoke.test"]},
        "queryStringParameters": None,
        "multiValueQueryStringParameters": None,
        "pathParameters": {"proxy": path.lstrip("/")},
        "stageVariables": None,
        "requestContext": {
            "resourcePath": "/{proxy+}",
            "httpMethod": method,
            "path": path,
            "protocol": "HTTP/1.1",
            "stage": "smoke",
            "requestId": "smoke",
            "identity": {"sourceIp": "127.0.0.1", "userAgent": "smoke-test"},
        },
        "body": None if body is None else json.dumps(body),
        "isBase64Encoded": False,
    }
    start = time.perf_counter()
    response = client.invoke(
        FunctionName=FUNCTION, Qualifier=alias, Payload=json.dumps(event).encode()
    )
    raw = response["Payload"].read().decode()
    if "FunctionError" in response:
        raise Failed(f"{method} {path} crashed: {raw[:500]}")
    head, _, text = raw.partition("\0" * 8)
    status = json.loads(head)["statusCode"]
    print(f"{method:4} {path:12} {status}  {time.perf_counter() - start:.1f}s")
    return status, text


def expect_ok(path: str, status: int, text: str) -> None:
    if status != 200:
        raise Failed(f"{path} answered {status}: {text[:500]}")


def check_reply(stream: str) -> None:
    """The chat must finish normally and give the handbook's answer."""
    reply, last = "", ""
    for block in stream.strip().split("\n\n"):
        name, _, data = block.partition("\ndata: ")
        last = name.removeprefix("event: ")
        if last == "token":
            reply += json.loads(data)["text"]
    if last != "done":
        raise Failed(f"/chat ended with '{last}' and not 'done': {stream[-500:]}")
    if ANSWER not in reply:
        raise Failed(f"/chat didn't say {ANSWER}: {reply[:500]}")


def smoke_test(client: Any, alias: str) -> None:
    """Run the checks in order. Raises Failed at the first problem."""
    for path in ("/health", "/scoreboard"):
        expect_ok(path, *call(client, alias, "GET", path))

    status, text = call(client, alias, "POST", "/session")
    if status == 503 and "off duty" in text:
        print("Tide is off duty, so the chat check is skipped.")
        return
    expect_ok("/session", status, text)

    body = {"session_id": json.loads(text)["session_id"], "message": QUESTION}
    status, text = call(client, alias, "POST", "/chat", body)
    expect_ok("/chat", status, text)
    check_reply(text)


def main() -> int:
    """Returns the process exit code: anything but 0 stops the release."""
    alias = sys.argv[1]
    # Wait as long as the function may run. No retries: a release that only
    # works the second time should be looked at.
    config = Config(read_timeout=70, retries={"total_max_attempts": 1})
    client = boto3.client("lambda", region_name="us-east-1", config=config)
    try:
        smoke_test(client, alias)
    except Failed as problem:
        print(f"FAIL: {problem}")
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
