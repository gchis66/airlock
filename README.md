# Airlock: Try to Break My Agent

A customer support agent for a fake outdoor gear store, built to be attacked. The model proposes actions. Plain Python code decides whether they run. A red-team eval suite in CI checks that on every push.

**Status:** under construction. Done: the policy engine (11 rules, 100% test coverage) and the LangGraph agent on Bedrock, with streaming, human approval for large refunds, and a terminal chat (`py -m airlock.cli`). Next: handbook search (RAG).

Built with Python, LangGraph, Amazon Bedrock (Claude Haiku 4.5, Guardrails, Titan embeddings), FastAPI, AWS Lambda and Terraform.
