# CODE_GENERATION_AGENT

Deterministic staging-only code generator. It discovers the existing replacement-policy API, generates a reusable policy contract under `agents/code_generation/staging/`, compiles it, inspects its AST, and reports the result without overwriting project implementations.

Run: `python3 agents/code_generation/run.py`
