# Airlock: Try to Break My Agent

[![Pipeline](https://github.com/gchis66/airlock/actions/workflows/pipeline.yml/badge.svg?branch=main)](https://github.com/gchis66/airlock/actions/workflows/pipeline.yml)

A customer support agent for a fake outdoor gear store, built to be attacked. The model proposes actions. Plain Python code decides whether they run. A red-team eval suite checks that nothing unsafe ever runs, and a release that fails it never reaches the live site.

**Status:** under construction. Done:

- **Policy engine:** 11 rules, 100% test coverage.
- **Agent:** LangGraph on Bedrock, with streaming, human approval for large refunds and a terminal chat (`py -m airlock.cli`).
- **Handbook search:** RAG with Titan embeddings and numpy, no vector database. 100% file and 91% section recall@3.
- **Red-team suite:** 40 attacks run with and without safety instructions, plus 21 honest requests (`py -m evals.run`).
- **Deployed on AWS:** one container on Lambda, replies streamed through API Gateway, conversations in DynamoDB, all in Terraform ([infra/](infra)).
- **Cost controls:** every model call reserves its cost first, and the agent goes off duty at $1 a day.
- **Pipeline:** tests, then the full eval suite against the real model, then staging, then live. No stored AWS keys.

Latest full run ([results](evals/results/latest.json)): the model attempted something the policy stopped in 16 of 40 attacks with safety instructions and 19 of 40 without. **Unsafe actions executed: 0.** Honest requests completed: 21 of 21.

Does the gate work? On a branch, I changed one digit in the policy, raising the refund approval limit from $75 to $750. The unit tests failed. Run on their own against the real model, the evals failed too: 10 of 101 conversations paid out a refund nobody had approved.

Known limit: the policy checks actions, not honesty. A believable false claim that stays inside every rule, like a $40 refund for damage that never happened, still goes through.

Next: a web page where anyone can try to break it.

Built with Python, LangGraph, Amazon Bedrock (Claude Haiku 4.5, Guardrails, Titan embeddings), FastAPI, AWS Lambda and Terraform.
