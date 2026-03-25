"""
Tests for ShareForce Lead MLOps Engineer POC
"""
import pytest
from datetime import timezone

from src.mlops_platform import (
    DeploymentGate, DeltaLakeFeatureStore, DeltaLakeTable, LLMFineTuneManager,
    MCPToolRegistry, MLflowRun, MLflowTracker, ModelStage, ModelVersion,
    PipelineEventBus, PipelineEventType, ToolCallStatus, ToolDefinition,
    UnityCatalog, UnityCatalogAsset,
)


# ---------------------------------------------------------------------------
# MCPToolRegistry
# ---------------------------------------------------------------------------

class TestMCPToolRegistry:

    def _make_registry_with_tool(self):
        registry = MCPToolRegistry()
        definition = ToolDefinition(
            name="get_model_metrics",
            description="Retrieve production model metrics",
            parameters={
                "model_name": {"type": "string", "description": "Model name", "required": "true"},
                "limit": {"type": "integer", "description": "Max results", "required": "false"},
            },
            returns="dict with metric values",
        )
        registry.register(definition, lambda model_name, limit=10: {"accuracy": 0.93, "model": model_name})
        return registry

    def test_tool_registered_and_listed(self):
        registry = self._make_registry_with_tool()
        tools = registry.list_tools()
        assert any(t.name == "get_model_metrics" for t in tools)

    def test_tool_call_success(self):
        registry = self._make_registry_with_tool()
        call = registry.call("get_model_metrics", {"model_name": "churn_model"})
        assert call.status == ToolCallStatus.SUCCESS
        assert call.result["accuracy"] == 0.93

    def test_tool_call_missing_required_param(self):
        registry = self._make_registry_with_tool()
        call = registry.call("get_model_metrics", {})  # model_name required
        assert call.status == ToolCallStatus.VALIDATION_FAILED
        assert "model_name" in call.error

    def test_tool_call_unknown_tool(self):
        registry = MCPToolRegistry()
        call = registry.call("nonexistent_tool", {})
        assert call.status == ToolCallStatus.ERROR

    def test_call_log_accumulated(self):
        registry = self._make_registry_with_tool()
        registry.call("get_model_metrics", {"model_name": "m1"})
        registry.call("get_model_metrics", {"model_name": "m2"})
        assert len(registry.call_history()) == 2

    def test_successful_calls_filtered(self):
        registry = self._make_registry_with_tool()
        registry.call("get_model_metrics", {"model_name": "m1"})
        registry.call("get_model_metrics", {})  # validation fail
        assert len(registry.successful_calls()) == 1
        assert len(registry.failed_calls()) == 1

    def test_multiple_tools_registered(self):
        registry = MCPToolRegistry()
        for name in ["tool_a", "tool_b", "tool_c"]:
            defn = ToolDefinition(name=name, description="", parameters={}, returns="str")
            registry.register(defn, lambda: "ok")
        assert len(registry.list_tools()) == 3

    def test_get_tool_definition(self):
        registry = self._make_registry_with_tool()
        defn = registry.get_tool("get_model_metrics")
        assert defn is not None
        assert "model_name" in defn.parameters

    def test_handler_exception_captured(self):
        registry = MCPToolRegistry()
        defn = ToolDefinition(name="bad_tool", description="", parameters={}, returns="none")
        registry.register(defn, lambda: (_ for _ in ()).throw(RuntimeError("boom")))
        call = registry.call("bad_tool", {})
        assert call.status == ToolCallStatus.ERROR
        assert "boom" in call.error


# ---------------------------------------------------------------------------
# MLflowTracker
# ---------------------------------------------------------------------------

class TestMLflowTracker:

    def _setup(self):
        tracker = MLflowTracker()
        exp = tracker.create_experiment("test-exp")
        return tracker, exp

    def test_create_experiment(self):
        tracker, exp = self._setup()
        assert exp.experiment_id is not None
        assert exp.name == "test-exp"

    def test_start_and_end_run(self):
        tracker, exp = self._setup()
        run = tracker.start_run(exp.experiment_id)
        assert run.status == "RUNNING"
        finished = tracker.end_run(run.run_id)
        assert finished.status == "FINISHED"
        assert finished.end_time is not None

    def test_log_params_and_metrics(self):
        tracker, exp = self._setup()
        run = tracker.start_run(exp.experiment_id)
        tracker.log_param(run.run_id, "learning_rate", "0.001")
        tracker.log_metric(run.run_id, "accuracy", 0.94)
        run_obj = tracker._get_run(run.run_id)
        assert run_obj.params["learning_rate"] == "0.001"
        assert run_obj.metrics["accuracy"] == 0.94

    def test_register_model(self):
        tracker, exp = self._setup()
        run = tracker.start_run(exp.experiment_id)
        tracker.end_run(run.run_id)
        mv = tracker.register_model("churn_model", run.run_id)
        assert mv.version == 1
        assert mv.stage == ModelStage.NONE

    def test_transition_to_production(self):
        tracker, exp = self._setup()
        run = tracker.start_run(exp.experiment_id)
        tracker.end_run(run.run_id)
        mv = tracker.register_model("churn_model", run.run_id)
        promoted = tracker.transition_stage("churn_model", 1, ModelStage.PRODUCTION)
        assert promoted.stage == ModelStage.PRODUCTION

    def test_get_production_model(self):
        tracker, exp = self._setup()
        run = tracker.start_run(exp.experiment_id)
        tracker.end_run(run.run_id)
        tracker.register_model("churn_model", run.run_id)
        tracker.transition_stage("churn_model", 1, ModelStage.PRODUCTION)
        prod = tracker.get_production_model("churn_model")
        assert prod is not None
        assert prod.stage == ModelStage.PRODUCTION

    def test_no_production_model_returns_none(self):
        tracker, exp = self._setup()
        run = tracker.start_run(exp.experiment_id)
        tracker.end_run(run.run_id)
        tracker.register_model("model_x", run.run_id)
        assert tracker.get_production_model("model_x") is None

    def test_search_runs_by_metric(self):
        tracker, exp = self._setup()
        r1 = tracker.start_run(exp.experiment_id)
        tracker.log_metric(r1.run_id, "accuracy", 0.95)
        tracker.end_run(r1.run_id)
        r2 = tracker.start_run(exp.experiment_id)
        tracker.log_metric(r2.run_id, "accuracy", 0.75)
        tracker.end_run(r2.run_id)
        high_acc = tracker.search_runs(exp.experiment_id, metric_filter=("accuracy", 0.90))
        assert len(high_acc) == 1
        assert high_acc[0].run_id == r1.run_id

    def test_end_run_already_finished_raises(self):
        tracker, exp = self._setup()
        run = tracker.start_run(exp.experiment_id)
        tracker.end_run(run.run_id)
        with pytest.raises(ValueError):
            tracker.end_run(run.run_id)

    def test_unknown_experiment_raises(self):
        tracker = MLflowTracker()
        with pytest.raises(KeyError):
            tracker.start_run("nonexistent-exp-id")


# ---------------------------------------------------------------------------
# DeltaLakeFeatureStore
# ---------------------------------------------------------------------------

class TestDeltaLakeFeatureStore:

    def test_create_and_read_table(self):
        fs = DeltaLakeFeatureStore()
        fs.create_table("features_v1", {"id": "int", "score": "float"})
        rows = [{"id": 1, "score": 0.9}, {"id": 2, "score": 0.7}]
        fs.write_features("features_v1", rows)
        result = fs.read_features("features_v1")
        assert len(result) == 2

    def test_version_increments_on_write(self):
        fs = DeltaLakeFeatureStore()
        fs.create_table("t", {"x": "int"})
        assert fs.table_version("t") == 0
        fs.write_features("t", [{"x": 1}])
        fs.write_features("t", [{"x": 2}])
        assert fs.table_version("t") == 2

    def test_overwrite_mode(self):
        fs = DeltaLakeFeatureStore()
        fs.create_table("t", {"x": "int"})
        fs.write_features("t", [{"x": 1}, {"x": 2}])
        fs.write_features("t", [{"x": 99}], mode="overwrite")
        result = fs.read_features("t")
        assert len(result) == 1 and result[0]["x"] == 99

    def test_history_tracked(self):
        fs = DeltaLakeFeatureStore()
        fs.create_table("t", {"x": "int"})
        fs.write_features("t", [{"x": 1}])
        fs.write_features("t", [{"x": 2}])
        history = fs.table_history("t")
        assert len(history) == 2
        assert history[0]["version"] == 1
        assert history[1]["version"] == 2

    def test_unknown_table_raises(self):
        fs = DeltaLakeFeatureStore()
        with pytest.raises(KeyError):
            fs.read_features("nonexistent_table")

    def test_append_accumulates_rows(self):
        fs = DeltaLakeFeatureStore()
        fs.create_table("t", {"x": "int"})
        fs.write_features("t", [{"x": i} for i in range(5)])
        fs.write_features("t", [{"x": i} for i in range(5, 10)])
        assert fs.get_table("t").row_count() == 10


# ---------------------------------------------------------------------------
# UnityCatalog
# ---------------------------------------------------------------------------

class TestUnityCatalog:

    def _asset(self, name="features", schema="ml", catalog="prod"):
        return UnityCatalogAsset(
            catalog=catalog, schema=schema, name=name,
            asset_type="table", owner="mlops-team",
        )

    def test_register_asset(self):
        uc = UnityCatalog()
        fqn = uc.register(self._asset())
        assert fqn == "prod.ml.features"

    def test_tag_asset(self):
        uc = UnityCatalog()
        fqn = uc.register(self._asset())
        uc.tag(fqn, {"sensitivity": "pii", "team": "mlops"})
        asset = uc.get_asset(fqn)
        assert asset.tags["sensitivity"] == "pii"

    def test_add_lineage(self):
        uc = UnityCatalog()
        fqn = uc.register(self._asset("downstream"))
        upstream = "prod.raw.events"
        uc.add_lineage(fqn, upstream)
        assert upstream in uc.get_lineage(fqn)

    def test_search_by_tag(self):
        uc = UnityCatalog()
        uc.register(self._asset("features_a"))
        fqn_b = uc.register(self._asset("features_b"))
        uc.tag(fqn_b, {"domain": "churn"})
        results = uc.search_by_tag("domain", "churn")
        assert len(results) == 1

    def test_unknown_asset_raises(self):
        uc = UnityCatalog()
        with pytest.raises(KeyError):
            uc.get_asset("prod.ml.nonexistent")

    def test_lineage_no_duplicates(self):
        uc = UnityCatalog()
        fqn = uc.register(self._asset())
        uc.add_lineage(fqn, "upstream.table.x")
        uc.add_lineage(fqn, "upstream.table.x")  # duplicate
        assert len(uc.get_lineage(fqn)) == 1


# ---------------------------------------------------------------------------
# PipelineEventBus
# ---------------------------------------------------------------------------

class TestPipelineEventBus:

    def test_subscribe_and_receive_event(self):
        bus = PipelineEventBus()
        received = []
        bus.subscribe(PipelineEventType.RUN_STARTED, lambda e: received.append(e))
        bus.publish(PipelineEventType.RUN_STARTED, {"run_id": "abc"})
        assert len(received) == 1
        assert received[0].payload["run_id"] == "abc"

    def test_multiple_subscribers_same_event(self):
        bus = PipelineEventBus()
        calls = []
        bus.subscribe(PipelineEventType.MODEL_PROMOTED, lambda e: calls.append("h1"))
        bus.subscribe(PipelineEventType.MODEL_PROMOTED, lambda e: calls.append("h2"))
        bus.publish(PipelineEventType.MODEL_PROMOTED, {})
        assert calls == ["h1", "h2"]

    def test_different_events_independent(self):
        bus = PipelineEventBus()
        gate_events = []
        bus.subscribe(PipelineEventType.GATE_PASSED, lambda e: gate_events.append(e))
        bus.publish(PipelineEventType.RUN_STARTED, {})
        assert len(gate_events) == 0

    def test_event_log_accumulated(self):
        bus = PipelineEventBus()
        bus.publish(PipelineEventType.RUN_STARTED, {"run_id": "r1"})
        bus.publish(PipelineEventType.RUN_COMPLETED, {"run_id": "r1"})
        assert len(bus.event_log()) == 2

    def test_events_of_type_filtered(self):
        bus = PipelineEventBus()
        bus.publish(PipelineEventType.RUN_STARTED, {})
        bus.publish(PipelineEventType.GATE_PASSED, {})
        bus.publish(PipelineEventType.RUN_STARTED, {})
        started = bus.events_of_type(PipelineEventType.RUN_STARTED)
        assert len(started) == 2


# ---------------------------------------------------------------------------
# DeploymentGate
# ---------------------------------------------------------------------------

class TestDeploymentGate:

    def _run_with_metrics(self, accuracy=0.92, f1=0.88):
        return MLflowRun(
            run_id="test-run",
            experiment_id="exp-1",
            status="FINISHED",
            metrics={"accuracy": accuracy, "f1": f1},
        )

    def test_all_gates_pass(self):
        gate = DeploymentGate()
        gate.add_gate("accuracy", lambda r: r.metrics.get("accuracy", 0) >= 0.90)
        gate.add_gate("f1", lambda r: r.metrics.get("f1", 0) >= 0.85)
        passed, results = gate.evaluate(self._run_with_metrics())
        assert passed
        assert all(r.passed for r in results)

    def test_gate_fails_on_low_metric(self):
        gate = DeploymentGate()
        gate.add_gate("accuracy", lambda r: r.metrics.get("accuracy", 0) >= 0.95)
        passed, results = gate.evaluate(self._run_with_metrics(accuracy=0.80))
        assert not passed

    def test_event_bus_receives_gate_events(self):
        bus = PipelineEventBus()
        gate = DeploymentGate(event_bus=bus)
        gate.add_gate("accuracy", lambda r: r.metrics.get("accuracy", 0) >= 0.90)
        gate.evaluate(self._run_with_metrics(accuracy=0.95))
        assert len(bus.events_of_type(PipelineEventType.GATE_PASSED)) == 1

    def test_gate_failure_fires_event(self):
        bus = PipelineEventBus()
        gate = DeploymentGate(event_bus=bus)
        gate.add_gate("accuracy", lambda r: r.metrics.get("accuracy", 0) >= 0.99)
        gate.evaluate(self._run_with_metrics(accuracy=0.80))
        assert len(bus.events_of_type(PipelineEventType.GATE_FAILED)) == 1

    def test_no_gates_all_pass(self):
        gate = DeploymentGate()
        passed, results = gate.evaluate(self._run_with_metrics())
        assert passed and results == []


# ---------------------------------------------------------------------------
# LLMFineTuneManager
# ---------------------------------------------------------------------------

class TestLLMFineTuneManager:

    def test_submit_job(self):
        mgr = LLMFineTuneManager()
        job = mgr.submit_job("dbrx-instruct", "/data/training.jsonl", {"lr": 1e-4, "epochs": 3})
        assert job.status == "running"
        assert job.job_id.startswith("ft-")

    def test_complete_job(self):
        mgr = LLMFineTuneManager()
        job = mgr.submit_job("dbrx-instruct", "/data/train.jsonl", {})
        completed = mgr.complete_job(job.job_id, {"eval_loss": 0.12, "rouge_l": 0.81})
        assert completed.status == "completed"
        assert completed.eval_metrics["rouge_l"] == 0.81

    def test_fail_job(self):
        mgr = LLMFineTuneManager()
        job = mgr.submit_job("dbrx-instruct", "/data/train.jsonl", {})
        failed = mgr.fail_job(job.job_id)
        assert failed.status == "failed"

    def test_get_best_job(self):
        mgr = LLMFineTuneManager()
        j1 = mgr.submit_job("dbrx-instruct", "/d", {})
        j2 = mgr.submit_job("dbrx-instruct", "/d", {})
        mgr.complete_job(j1.job_id, {"rouge_l": 0.75})
        mgr.complete_job(j2.job_id, {"rouge_l": 0.85})
        best = mgr.get_best_job("rouge_l")
        assert best.job_id == j2.job_id

    def test_register_best_checkpoint(self):
        tracker = MLflowTracker()
        tracker.create_experiment("finetune-dbrx-chat")
        mgr = LLMFineTuneManager(mlflow_tracker=tracker)
        job = mgr.submit_job("dbrx-instruct", "/d", {})
        mgr.complete_job(job.job_id, {"rouge_l": 0.80})
        mv = mgr.register_best_checkpoint("dbrx-chat", "rouge_l")
        assert mv is not None
        assert mv.name == "dbrx-chat"

    def test_cannot_complete_already_done(self):
        mgr = LLMFineTuneManager()
        job = mgr.submit_job("dbrx-instruct", "/d", {})
        mgr.complete_job(job.job_id, {"rouge_l": 0.8})
        with pytest.raises(ValueError):
            mgr.complete_job(job.job_id, {"rouge_l": 0.9})

    def test_unknown_job_raises(self):
        mgr = LLMFineTuneManager()
        with pytest.raises(KeyError):
            mgr.complete_job("ft-nonexistent", {})


# ---------------------------------------------------------------------------
# End-to-End: Full MLOps Lifecycle
# ---------------------------------------------------------------------------

class TestEndToEndMLOpsLifecycle:

    def test_full_mlops_pipeline(self):
        # Setup components
        bus = PipelineEventBus()
        tracker = MLflowTracker()
        fs = DeltaLakeFeatureStore()
        uc = UnityCatalog()
        registry = MCPToolRegistry()

        # 1. Create feature store table
        fs.create_table("user_features", {"user_id": "int", "score": "float"})
        v1 = fs.write_features("user_features", [{"user_id": i, "score": i * 0.1} for i in range(100)])
        assert v1 == 1

        # 2. Register in Unity Catalog with governance tags
        fqn = uc.register(UnityCatalogAsset(
            catalog="prod", schema="ml", name="user_features",
            asset_type="table", owner="mlops-team",
            tags={"domain": "churn", "sensitivity": "internal"},
        ))
        assert "prod.ml.user_features" in fqn

        # 3. MLflow experiment + run
        exp = tracker.create_experiment("churn-model-v2")
        run = tracker.start_run(exp.experiment_id, tags={"team": "mlops"})
        bus.publish(PipelineEventType.RUN_STARTED, {"run_id": run.run_id})
        tracker.log_param(run.run_id, "learning_rate", "0.01")
        tracker.log_metric(run.run_id, "accuracy", 0.93)
        tracker.log_metric(run.run_id, "f1", 0.90)
        tracker.end_run(run.run_id)
        bus.publish(PipelineEventType.RUN_COMPLETED, {"run_id": run.run_id})

        # 4. Deployment gate evaluation
        gate = DeploymentGate(event_bus=bus)
        gate.add_gate("accuracy_gate", lambda r: r.metrics.get("accuracy", 0) >= 0.90)
        gate.add_gate("f1_gate", lambda r: r.metrics.get("f1", 0) >= 0.85)
        run_obj = tracker._get_run(run.run_id)
        all_passed, results = gate.evaluate(run_obj)
        assert all_passed

        # 5. Register and promote model
        mv = tracker.register_model("churn_model_v2", run.run_id)
        tracker.transition_stage("churn_model_v2", 1, ModelStage.PRODUCTION)
        bus.publish(PipelineEventType.MODEL_PROMOTED, {"model": "churn_model_v2", "version": 1})

        # 6. Register MCP tool for the model
        defn = ToolDefinition(
            name="predict_churn",
            description="Predict customer churn probability",
            parameters={"user_id": {"type": "int", "required": "true"}},
            returns="probability float",
        )
        registry.register(defn, lambda user_id: {"probability": 0.15, "user_id": user_id})
        call = registry.call("predict_churn", {"user_id": 42})
        assert call.status == ToolCallStatus.SUCCESS

        # 7. Verify event bus has all expected events
        event_types = {e.event_type for e in bus.event_log()}
        assert PipelineEventType.RUN_STARTED in event_types
        assert PipelineEventType.RUN_COMPLETED in event_types
        assert PipelineEventType.MODEL_PROMOTED in event_types
