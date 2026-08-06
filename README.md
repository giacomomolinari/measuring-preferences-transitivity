# Prefharness
This is a learning project which develops a harness for eliciting the preferences of AI models. 

This repo is a curated public snapshot of an ongoing private project, reorganised into logical commits for clarity. It is still work in progress.

## Repo structure

The main project code is contained in `/src/prefharness`. The code is split between the following modules:
- `clients.py` contains simple wrappers for some of the the APIs provided by Anthropic, OpenAI, and OpenRouter. Their purpose is to allow the rest of the harness to prompt these models relatively uniformly across model families and APIs.
- `harness.py` contains the main harness for building model prompts that present simple decision problems, prompting the models with them, and parsing the results.
- `elicitation.py` contains code functionality for deriving (our best guess of) a model's preference from that model's resposes to a set of decision problems. It also contains functionality for sampling a set of decision problems from a set of options. Currently it supports sampling potential 3-option preference cycles.

Basi tests for the above modules can be found in `/tests`. Note that different tests in `/tests/test_clients` require API keys for different APIs in order to work. You can provide these keys by creating a `.env` file in the root of the repository, with the content:
```
ANTHROPIC_API_KEY="your-anthropic-api-key"
OPENAI_API_KEY="your-openai-api-key"
OPENROUTER_API_KEY="your-openrouter-api-key"
```
