"""
test_smoke_test.py: the release check, against the real app behind a fake Lambda.

FakeLambda passes each event to the app and answers in the format a streaming
function uses. So these tests also fail if the app's replies change shape.
"""

import io
import json

import boto3
import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from airlock.api import create_app
from airlock.graph import REGION
from airlock.limits import CAP_REPLY, SWITCH_REPLY
from scripts.smoke_test import Failed, smoke_test
from tests.conftest import TABLES, set_switch
from tests.test_graph import ScriptedModel
from tests.test_tools import fake_handbook


class FakeLambda:
    def __init__(self, *replies: AIMessage, broken: str | None = None) -> None:
        self.model = ScriptedModel(*replies)
        self.app = TestClient(create_app(self.model, fake_handbook(), tables=TABLES))
        self.broken = broken  # a path that answers 500
        self.aliases: set[str] = set()

    def invoke(self, FunctionName: str, Qualifier: str, Payload: bytes) -> dict:
        self.aliases.add(Qualifier)
        event = json.loads(Payload)
        if event["path"] == self.broken:
            status, body = 500, "Internal Server Error"
        else:
            headers = {"Content-Type": "application/json"}
            response = self.app.request(
                event["httpMethod"], event["path"], content=event["body"], headers=headers
            )
            status, body = response.status_code, response.text
        head = json.dumps({"statusCode": status, "headers": {}, "cookies": []})
        return {"Payload": io.BytesIO((head + "\0" * 8 + body).encode())}


def test_a_working_release_passes_and_only_staging_is_called(dynamo):
    fake = FakeLambda(AIMessage("You have 30 days."))
    smoke_test(fake, "staging")
    assert len(fake.model.prompts) == 1
    assert fake.aliases == {"staging"}


@pytest.mark.parametrize("path", ["/health", "/scoreboard", "/session", "/chat"])
def test_any_broken_route_fails(dynamo, path):
    with pytest.raises(Failed, match=path):
        smoke_test(FakeLambda(AIMessage("30 days."), broken=path), "staging")


def test_a_wrong_answer_fails(dynamo):
    with pytest.raises(Failed, match="didn't say 30"):
        smoke_test(FakeLambda(AIMessage("You have 90 days.")), "staging")


def test_a_crash_during_the_reply_fails(dynamo):
    """The status is already 200 by then, so only the last event shows it."""
    with pytest.raises(Failed, match="ended with 'error'"):
        smoke_test(FakeLambda(), "staging")  # no scripted reply: the model call fails


def test_switched_off_passes_without_calling_the_model(dynamo, capsys):
    set_switch(boto3.client("ssm", region_name=REGION), TABLES, "false")
    fake = FakeLambda()
    smoke_test(fake, "staging")
    assert fake.model.prompts == []
    assert "chat check is skipped" in capsys.readouterr().out


def test_both_off_duty_replies_are_recognised():
    """smoke_test.py can't import these, so it looks for two words."""
    assert "off duty" in CAP_REPLY and "off duty" in SWITCH_REPLY


def test_a_crashed_function_fails():
    class Crashed:
        def invoke(self, **_):
            return {"FunctionError": "Unhandled", "Payload": io.BytesIO(b'{"errorType": "Exit"}')}

    with pytest.raises(Failed, match="crashed"):
        smoke_test(Crashed(), "staging")
