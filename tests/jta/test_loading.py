"""Configuration provenance contracts over original and reference behavior."""

import json

import pytest
import torch

from tests.jta.loading_cases import CASES, evaluate_case, evaluate_events, run_case


@pytest.mark.parametrize(
    "target,condition",
    [
        (target, condition)
        for target, conditions in CASES.items()
        for condition in conditions
        if target != "LF12" or condition == "cpu"
    ],
)
@pytest.mark.parametrize("implementation", ["bug", "fixed"])
def test_loading_cases_execute_and_serialize(target, condition, implementation):
    result = run_case(target, condition, implementation)
    assert result["execution"], result
    json.dumps(result)
    assert result["alarm"] == result["infection"]
    if not (target == "LF11" and condition == "local_missing" and implementation == "fixed"):
        assert result["events"]


@pytest.mark.parametrize(
    "target,condition",
    [
        ("LF8", "pinned_revision"),
        ("LF9", "unsupported_signature"),
        ("LF10", "compile_requested"),
        ("LF11", "local_missing"),
    ],
)
def test_original_violation_and_reference_behavior(target, condition):
    original = run_case(target, condition)
    reference = run_case(target, condition, "fixed")
    assert original["activation"] and original["infection"] and original["alarm"]
    assert reference["activation"] and not reference["infection"] and not reference["alarm"]
    assert evaluate_case(target, original["inputs"], original["observed"])["verdict"] == "VIOLATION"


@pytest.mark.parametrize(
    "target,condition",
    [
        ("LF8", "pinned_revision"),
        ("LF9", "unsupported_signature"),
        ("LF10", "compile_requested"),
    ],
)
def test_observation_keeps_original_outcome(target, condition):
    off = run_case(target, condition, observe=False)
    on = run_case(target, condition, observe=True)
    assert not off["events"]
    assert off["observed"] == on["observed"]
    assert off["alarm"] == on["alarm"]


def test_unknown_rtc_semantics_not_reported_as_compatible():
    result = run_case("LF9", "unknown_kwargs")
    assert result["decision"]["verdict"] == "UNKNOWN"
    assert not result["alarm"]


@pytest.mark.parametrize(
    "target,condition",
    [
        ("LF8", "pinned_revision"),
        ("LF9", "unsupported_signature"),
        ("LF10", "compile_requested"),
        ("LF10", "compile_failed_backend"),
        ("LF11", "local_missing"),
    ],
)
def test_source_bridge_detects_original_without_spy_results(target, condition):
    result = run_case(target, condition)
    decision = evaluate_events(target, result["inputs"], result["events"])
    assert decision["verdict"] == "VIOLATION"
    assert evaluate_events(target, result["inputs"], [])["verdict"] == "UNKNOWN"


def test_incompatible_act_call_fails_in_actual_rtc_worker():
    result = run_case("LF9", "unsupported_signature")
    assert result["observed"]["native_error_count"] == 10
    assert result["observed"]["runtime_call"] == "TypeError"
    assert result["observed"]["worker_failed"]
    assert result["observed"]["shutdown_propagated"]


def test_revision_crosses_config_weights_and_processor_loaders():
    result = run_case("LF8", "pinned_revision", "fixed")
    filenames = {call["filename"] for call in result["observed"]["loader_calls"]}
    assert {
        "config.json",
        "model.safetensors",
        "policy_preprocessor.json",
        "policy_postprocessor.json",
    } <= filenames
    assert all(call["revision"] == "frozen-B" for call in result["observed"]["loader_calls"])
    assert result["observed"]["preprocessed_value"] == pytest.approx(-1.0)
    assert result["observed"]["output"] == pytest.approx(6.0)


def test_local_processor_state_is_used_by_real_pipeline():
    result = run_case("LF11", "local_present")
    assert result["observed"]["processed_value"] == pytest.approx(9.0)
    assert not result["observed"]["hub_calls"]


def test_failed_compile_reference_preserves_fallback_without_claiming_compilation():
    result = run_case("LF10", "compile_failed_backend", "fixed")
    assert not result["observed"]["configured"]
    assert not result["observed"]["downstream_compile_flag"]
    assert result["observed"]["executed_output"] == 3.0
    assert result["source_decision"]["verdict"] == "PASS"


@pytest.mark.parametrize(
    "target,condition,removed",
    [
        ("LF8", "default_revision", "processor_load_call"),
        ("LF10", "compile_requested", "compile_attempted"),
        ("LF11", "remote_source", "processor_state_hub_call"),
    ],
)
def test_missing_source_events_are_unknown(target, condition, removed):
    result = run_case(target, condition, "fixed")
    filtered = [event for event in result["events"] if event["kind"] != removed]
    assert evaluate_events(target, result["inputs"], filtered)["verdict"] == "UNKNOWN"


def test_bounded_recorder_loss_does_not_become_a_source_pass():
    result = run_case("LF8", "pinned_revision", max_events=1)
    assert result["evidence_status"]["dropped"] > 0
    assert not result["evidence_status"]["complete"]
    assert result["source_decision"]["verdict"] == "UNKNOWN"
    assert result["decision"]["verdict"] == "VIOLATION"


@pytest.mark.parametrize(
    "kind,field,value",
    [
        ("processor_state_resolved", "source_kind", "missing"),
        ("processor_state_resolved", "source_kind", None),
        ("processor_state_resolved", "source_kind", "unresolved"),
        ("processor_state_hub_call", "local_source", "missing"),
        ("processor_state_hub_call", "local_source", None),
        ("processor_state_hub_call", "local_source", "false"),
    ],
)
def test_incomplete_source_fields_remain_unknown(kind, field, value):
    # 来源字段缺失或类型不符不能被解释为合法远端加载。
    events = [
        {"sequence": 1, "kind": "processor_load_call", "facts": {}},
        {"sequence": 2, "kind": "processor_state_hub_call", "facts": {"local_source": False}},
        {"sequence": 3, "kind": "processor_state_resolved", "facts": {"source_kind": "hub"}},
    ]
    facts = next(event["facts"] for event in events if event["kind"] == kind)
    if value == "missing":
        del facts[field]
    else:
        facts[field] = value
    assert evaluate_events("LF11", {"source_kind": "remote"}, events)["verdict"] == "UNKNOWN"


@pytest.mark.parametrize("device_argument", ["cpu", "cuda:1", "cuda"])
def test_device_argument_without_tensor_placement_remains_unknown(device_argument):
    """A loader argument alone cannot prove physical tensor placement."""
    inputs = {"requested_device": device_argument, "current_cuda_device": 1}
    events = [
        {"sequence": 1, "kind": "safetensors_load_call", "facts": {"device_argument": device_argument}}
    ]
    assert evaluate_events("LF12", inputs, events)["verdict"] == "UNKNOWN"


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < 2, reason="two real GPUs required"
)
@pytest.mark.parametrize("condition", ["cuda_current_1", "cuda_current_0", "explicit_cuda_1"])
@pytest.mark.parametrize("implementation", ["bug", "fixed"])
def test_real_safetensors_device_placement(condition, implementation):
    result = run_case("LF12", condition, implementation)
    assert result["execution"]
    assert result["alarm"] == (condition == "cuda_current_1" and implementation == "bug")
    assert result["observed"]["weight"] == 5.0
