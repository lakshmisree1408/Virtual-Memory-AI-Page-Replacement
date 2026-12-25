# Deterministic agent workflow coordinator

The project contains eight independently invokable deterministic Python task agents. They are reproducible workflows, not continuously running or LLM-powered autonomous agents.

## Development agents

```bash
python3 agents/coordinator.py codegen
python3 agents/coordinator.py implementation
python3 agents/coordinator.py debugging
python3 agents/coordinator.py testing
python3 agents/coordinator.py frontend
python3 agents/coordinator.py backend
```

- **CODE_GENERATION_AGENT** generates and validates code only in `agents/code_generation/staging/`.
- **IMPLEMENTATION_AGENT** audits component and frontend/backend integration.
- **DEBUGGING_AGENT** runs syntax/log/error-handling diagnostics without applying fixes.
- **TESTING_AGENT** runs functional tests and simulator-control tests. Scientific result validation remains with TEST_EVALUATION_AGENT.
- **FRONTEND_DEVELOPMENT_AGENT** performs a static Streamlit structure and responsiveness audit.
- **BACKEND_DEVELOPMENT_AGENT** exercises policy behavior, state transitions, GRU loading, and causal boundaries.

Each development agent writes its Markdown report and structured JSON execution log below `reports/agent_validation/`.

## Existing research-validation agents

```bash
python3 agents/coordinator.py data
python3 agents/coordinator.py test
python3 agents/coordinator.py both
python3 agents/coordinator.py both --smoke
python3 agents/coordinator.py both --validate-v2
python3 agents/coordinator.py both --prepare-hybrid
python3 agents/coordinator.py both --validate-hybrid
```

Their outputs remain isolated:

- `reports/data_diagnostics/`
- `reports/test_evaluation/`

## Complete workflow

```bash
python3 agents/coordinator.py all
```

`all` runs the six development agents, DATA_DIAGNOSTICS_AGENT, and TEST_EVALUATION_AGENT sequentially. It records each exit code, checks protected files before and after, and creates:

- `reports/agent_validation/coordinator_execution.md`
- `reports/agent_validation/consolidated_agent_report.md`

Datasets, checkpoints, baseline snapshots, algorithms, dashboards, and frozen result files are treated as protected inputs. Only the code-generation agent writes generated code, and it writes exclusively to its isolated staging directory.
