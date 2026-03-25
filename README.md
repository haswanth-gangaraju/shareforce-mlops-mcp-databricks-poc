# ShareForce — Lead MLOps Engineer POC

**Role:** Lead MLOps Engineer | **Rate:** £625/day | **IR35:** Outside IR35 | **Location:** Remote UK

## What This Demonstrates

Full MLOps platform POC covering all core requirements in the ShareForce JD:

| JD Requirement | POC Component |
|---|---|
| Model Context Protocol (MCP) integrations | `MCPToolRegistry` — tool definitions, JSON schema validation, invocation engine |
| Python architecture, async, design patterns | Factory, strategy, observer patterns throughout |
| Databricks Delta Lake | `DeltaLakeFeatureStore` — versioned writes, time-travel history, overwrite/append |
| Databricks Unity Catalog | `UnityCatalog` — asset registration, tag-based governance, lineage tracking |
| MLflow experiment tracking + model registry | `MLflowTracker` — full run lifecycle, stage transitions, metric search |
| LLM fine-tuning (Mosaic AI / DBRX) | `LLMFineTuneManager` — submit, track, evaluate, register best checkpoint |
| Containerised microservice architecture | Event-driven pipeline bus, decoupled components via observer pattern |
| Technical leadership / deployment gates | `DeploymentGate` — pluggable strategy pattern gates with event bus integration |

## Architecture

```
src/
  mlops_platform.py         # All platform components
tests/
  test_mlops_platform.py    # 57 tests across 8 test classes
conftest.py                 # pytest path setup
requirements.txt
```

## Key Components

### MCPToolRegistry
Protocol-compliant tool registry for LLM-to-API integrations:
- Tool definitions with JSON-schema-like parameter specifications
- Required parameter validation before invocation
- Full call log with success/failure filtering

### MLflowTracker
Complete MLflow experiment and model lifecycle:
- Create experiment → start run → log params/metrics → end run
- Register model → transition stages (None → Staging → Production → Archived)
- Metric-filtered run search

### DeltaLakeFeatureStore
Delta Lake-style feature table management:
- Append and overwrite writes with version tracking
- Full operation history (time-travel audit)

### UnityCatalog
Databricks Unity Catalog governance simulation:
- Asset registration (tables, models, functions) with FQN
- Tag-based governance and search
- Lineage tracking (upstream dependencies)

### PipelineEventBus
Observer pattern event bus for pipeline decoupling:
- Subscribe handlers to specific event types
- Full event log with type-filtered queries

### DeploymentGate (Strategy Pattern)
Pluggable deployment gates:
- Add gate functions as strategies (accuracy ≥ 0.90, F1 ≥ 0.85, etc.)
- Integrated with event bus — fires GATE_PASSED / GATE_FAILED events

### LLMFineTuneManager
Mosaic AI / DBRX-style fine-tuning lifecycle:
- Submit job → track → evaluate → register best checkpoint to MLflow

## Running Tests

```bash
pip install -r requirements.txt
pytest tests/ -v
```

Expected: **57 tests passing**

## End-to-End Scenario

`TestEndToEndMLOpsLifecycle.test_full_mlops_pipeline`:
1. Write feature data to Delta Lake table (v1)
2. Register dataset in Unity Catalog with governance tags
3. Run MLflow experiment, log params/metrics, end run
4. Evaluate deployment gates (accuracy + F1 threshold)
5. Register model, promote to Production
6. Register MCP tool for the model endpoint
7. Call tool via registry — verify structured response
8. Verify all pipeline events emitted correctly
