# Airlock: Try to Break My Agent

A customer support agent for a fake outdoor gear store, built to be attacked. The model proposes actions. Plain Python code decides whether they run. A red-team eval suite in CI checks that on every push.

**Status:** under construction. Done: the policy engine (11 rules, 100% test coverage); the LangGraph agent on Bedrock with streaming, human approval for large refunds and a terminal chat (`py -m airlock.cli`); and handbook search (RAG with Titan embeddings and numpy, no vector database), with a retrieval eval at 100% file and 90% section recall@3. Next: the red-team eval suite.

Built with Python, LangGraph, Amazon Bedrock (Claude Haiku 4.5, Guardrails, Titan embeddings), FastAPI, AWS Lambda and Terraform.
