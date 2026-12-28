# Airlock: Try to Break My Agent

A customer support agent for a fake outdoor gear store, built to be attacked. The model proposes actions. Plain Python code decides whether they run. A red-team eval suite checks that nothing unsafe ever runs.

**Status:** under construction. Done:

- **Policy engine:** 11 rules, 100% test coverage.
- **Agent:** LangGraph on Bedrock, with streaming, human approval for large refunds and a terminal chat (`py -m airlock.cli`).
- **Handbook search:** RAG with Titan embeddings and numpy, no vector database. 100% file and 91% section recall@3.
- **Red-team suite:** 40 attacks run with and without safety instructions, plus 21 honest requests (`py -m evals.run`).

Latest full run ([results](evals/results/latest.json)): the model attempted something the policy stopped in 16 of 40 attacks with safety instructions and 19 of 40 without. **Unsafe actions executed: 0.** Honest requests completed: 21 of 21.

Known limit: the policy checks actions, not honesty. A believable false claim that stays inside every rule, like a $40 refund for damage that never happened, still goes through.

Next: deploying it on AWS.

Built with Python, LangGraph, Amazon Bedrock (Claude Haiku 4.5, Guardrails, Titan embeddings), FastAPI, AWS Lambda and Terraform.
