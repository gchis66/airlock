"""
conftest.py: fixtures every test file can use.
"""

import boto3
import pytest
from moto import mock_aws

from airlock.graph import REGION

TABLES = "test"  # the table prefix used in tests


@pytest.fixture(autouse=True)
def no_real_aws(monkeypatch):
    """Every test: forget any AWS or table settings from the terminal."""
    for name in (
        "AWS_PROFILE",
        "AWS_ENDPOINT_URL",
        "AWS_ENDPOINT_URL_DYNAMODB",
        "AWS_ENDPOINT_URL_SSM",
        "AIRLOCK_TABLES",
    ):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def dynamo():
    """A client for a simulated DynamoDB (moto) with our three tables, and
    the off switch set to on."""
    with mock_aws():
        client = boto3.client("dynamodb", region_name=REGION)
        create_tables(client, TABLES)
        set_switch(boto3.client("ssm", region_name=REGION), TABLES, "true")
        yield client


def set_switch(ssm, prefix: str, value: str) -> None:
    ssm.put_parameter(Name=f"/{prefix}/enabled", Value=value, Type="String", Overwrite=True)


def create_tables(client, prefix: str) -> None:
    """The same three tables and keys Terraform creates."""
    keys = {"sessions": ["session_id"], "checkpoints": ["PK", "SK"], "counters": ["id"]}
    for name, columns in keys.items():
        client.create_table(
            TableName=f"{prefix}-{name}",
            BillingMode="PAY_PER_REQUEST",
            KeySchema=[
                {"AttributeName": column, "KeyType": kind}
                for column, kind in zip(columns, ("HASH", "RANGE"), strict=False)
            ],
            AttributeDefinitions=[
                {"AttributeName": column, "AttributeType": "S"} for column in columns
            ],
        )
