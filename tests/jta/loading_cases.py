"""Offline, executable development cases for configuration provenance contracts.

The small policy and robot are declared substitutes. Production loading, rollout
assembly, compilation and processor state resolution remain the executed code.
Reference repairs are test-only shims, not complete upstream release backports.
"""

from __future__ import annotations

import inspect
import json
from contextlib import ExitStack, chdir, nullcontext
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.types import FeatureType, NormalizationMode, PolicyFeature
from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.processor.normalize_processor import NormalizerProcessorStep
from lerobot.processor.pipeline import DataProcessorPipeline
from lerobot.rollout.configs import RolloutConfig
from lerobot.rollout.inference.factory import RTCInferenceConfig, SyncInferenceConfig

CASES = {
    "LF8": ("pinned_revision", "default_revision", "local_revision"),
    "LF9": ("supported", "unsupported_signature", "unknown_kwargs"),
    "LF10": ("compile_requested", "compile_disabled", "compile_failed_backend"),
    "LF11": ("local_present", "local_missing", "remote_source"),
    "LF12": ("cuda_current_1", "cuda_current_0", "explicit_cuda_1", "cpu"),
}


class ReferenceCompatibilityError(ValueError):
    """Only the explicit reference compatibility check raises this exception."""


class ReferenceLocalStateError(FileNotFoundError):
    """Only the explicit local-state reference check raises this exception."""


@PreTrainedConfig.register_subclass("jta_loading_fixture")
@dataclass
class LoadingConfig(PreTrainedConfig):
    """One-dimensional deterministic loading fixture, not a trained policy."""

    @property
    def observation_delta_indices(self):
        return None

    @property
    def action_delta_indices(self):
        return [0]

    @property
    def reward_delta_indices(self):
        return None

    def get_optimizer_preset(self):
        return None

    def get_scheduler_preset(self):
        return None

    def validate_features(self):
        return None


class LoadingPolicy(PreTrainedPolicy):
    config_class = LoadingConfig
    name = "jta_loading_fixture"

    def __init__(self, config):
        super().__init__(config)
        self.weight = torch.nn.Parameter(torch.tensor([0.0]))

    def get_optim_params(self):
        return self.parameters()

    def reset(self):
        return None

    def forward(self, batch):
        return self.weight.sum(), {}

    def select_action(self, batch):
        return self.predict_action_chunk(batch)[:, 0]

    def predict_action_chunk(self, batch, **kwargs):
        return self.weight.reshape(1, 1, 1) + batch["observation.state"].reshape(1, 1, 1)


class IncompatiblePolicy(LoadingPolicy):
    def predict_action_chunk(self, batch):
        return super().predict_action_chunk(batch)


class RecordingRobot:
    """No hardware; only rollout assembly and deterministic observations."""

    name = "jta_loading_robot"
    robot_type = "jta_loading_robot"
    observation_features = {"joint.pos": float}
    action_features = {"joint.pos": float}
    cameras = {}

    def __init__(self):
        self.is_connected = False

    def connect(self):
        self.is_connected = True

    def get_observation(self):
        return {"joint.pos": 1.0}

    def send_action(self, action):
        return dict(action)

    def disconnect(self):
        self.is_connected = False


def _policy_config(revision=None, source="jta-fixture/policy", device="cpu"):
    return LoadingConfig(
        device=device,
        pretrained_path=Path(source),
        pretrained_revision=revision,
        input_features={"observation.state": PolicyFeature(FeatureType.STATE, (1,))},
        output_features={"action": PolicyFeature(FeatureType.ACTION, (1,))},
    )


def _assemble(
    stack,
    config,
    policy_class=LoadingPolicy,
    rtc=False,
    compile_requested=False,
    compile_backend="eager",
    config_source=None,
    real_processors=False,
):
    """Exercise the real context builder with only external policy/hardware replaced."""
    import lerobot.rollout.context as context

    stack.enter_context(patch.object(context, "get_policy_class", return_value=policy_class))
    stack.enter_context(patch.object(context, "make_robot_from_config", return_value=RecordingRobot()))
    if not real_processors:
        stack.enter_context(
            patch.object(
                context,
                "make_pre_post_processors",
                return_value=(DataProcessorPipeline(steps=[]), DataProcessorPipeline(steps=[])),
            )
        )
    stack.enter_context(patch("lerobot.rollout.configs.parser.get_path_arg", return_value=config_source))
    cfg = RolloutConfig(
        robot=SimpleNamespace(type="jta_loading_robot"),
        policy=config if config_source is None else None,
        device="cpu",
        inference=RTCInferenceConfig() if rtc else SyncInferenceConfig(),
        use_torch_compile=compile_requested,
        torch_compile_backend=compile_backend,
    )
    return context.build_rollout_context(cfg, Event())


def _revision_case(condition, implementation, directory, stack):
    import lerobot.configs.policies as policy_configs
    import lerobot.policies.pretrained as pretrained
    import lerobot.processor.pipeline as pipeline
    import lerobot.rollout.context as context
    from lerobot.processor.device_processor import DeviceProcessorStep
    from lerobot.processor.rename_processor import RenameObservationsProcessorStep

    expected_revision = "frozen-B" if condition != "default_revision" else None
    artifacts = {None: directory / "default", "frozen-B": directory / "pinned"}
    for revision, folder in artifacts.items():
        folder.mkdir()
        _policy_config()._save_pretrained(folder)
        save_file({"weight": torch.tensor([7.0 if revision else 2.0])}, folder / "model.safetensors")
        normalizer = NormalizerProcessorStep(
            features={"observation.state": PolicyFeature(FeatureType.STATE, (1,))},
            norm_map={FeatureType.STATE: NormalizationMode.MEAN_STD},
            device="cpu",
        )
        pre_config = {
            "name": "revision preprocessor",
            "steps": [
                {
                    "registry_name": "device_processor",
                    "config": DeviceProcessorStep(device="cpu").get_config(),
                },
                {
                    "registry_name": "rename_observations_processor",
                    "config": RenameObservationsProcessorStep(rename_map={}).get_config(),
                },
                {
                    "registry_name": "normalizer_processor",
                    "config": normalizer.get_config(),
                    "state_file": "state.safetensors",
                },
            ],
        }
        (folder / "policy_preprocessor.json").write_text(json.dumps(pre_config))
        (folder / "policy_postprocessor.json").write_text(
            json.dumps({"name": "identity postprocessor", "steps": []})
        )
        save_file(
            {
                "observation.state.mean": torch.tensor([2.0 if revision else 0.0]),
                "observation.state.std": torch.tensor([1.0]),
            },
            folder / "state.safetensors",
        )
    calls = []

    def hub_download(**kwargs):
        calls.append({"revision": kwargs.get("revision"), "filename": kwargs["filename"]})
        return str(artifacts[kwargs.get("revision")] / kwargs["filename"])

    stack.enter_context(patch.object(pretrained, "hf_hub_download", side_effect=hub_download))
    stack.enter_context(patch.object(policy_configs, "hf_hub_download", side_effect=hub_download))
    stack.enter_context(patch.object(pipeline, "hf_hub_download", side_effect=hub_download))
    overrides = [f"--pretrained_revision={expected_revision}"] if expected_revision else []
    stack.enter_context(patch("lerobot.rollout.configs.parser.get_cli_overrides", return_value=overrides))
    base_loader = LoadingPolicy.from_pretrained.__func__
    if implementation == "fixed":
        # Only the missing revision forwarding is repaired in this reference shim.
        def repaired_loader(cls, source, **kwargs):
            kwargs["revision"] = kwargs["config"].pretrained_revision
            return base_loader(cls, source, **kwargs)

        stack.enter_context(patch.object(LoadingPolicy, "from_pretrained", classmethod(repaired_loader)))
        original_config_loader = PreTrainedConfig.from_pretrained.__func__

        def repaired_config_loader(cls, source, **kwargs):
            kwargs["revision"] = expected_revision
            return original_config_loader(cls, source, **kwargs)

        stack.enter_context(
            patch.object(PreTrainedConfig, "from_pretrained", classmethod(repaired_config_loader))
        )
        original_processors = context.make_pre_post_processors

        def repaired_processors(**kwargs):
            kwargs["pretrained_revision"] = kwargs["policy_cfg"].pretrained_revision
            return original_processors(**kwargs)

        stack.enter_context(
            patch.object(context, "make_pre_post_processors", side_effect=repaired_processors)
        )
    local = condition == "local_revision"
    source = str(artifacts["frozen-B"]) if local else "jta-fixture/policy"
    ctx = _assemble(stack, _policy_config(expected_revision), config_source=source, real_processors=True)
    preprocessed = ctx.policy.preprocessor({"observation.state": torch.tensor([[1.0]])})
    action = ctx.policy.policy.select_action(preprocessed)
    value = float(ctx.policy.postprocessor(action).item())
    expected_value = 6.0 if expected_revision else 3.0
    return (
        {
            "requested_revision": expected_revision,
            "probe_input": 1.0,
            "source_kind": "local" if local else "hub",
        },
        {"expected_output": expected_value, "kind": "independent_fixture_artifact"},
        {
            "loader_calls": calls,
            "output": value,
            "assembly_completed": True,
            "preprocessed_value": float(preprocessed["observation.state"].item()),
        },
        expected_revision is not None and not local,
        abs(value - expected_value) > 1e-6,
        None,
    )


def _compatibility_case(condition, implementation, directory, stack):
    import lerobot.rollout.context as context
    import lerobot.rollout.inference.rtc as rtc_module

    policy_class = IncompatiblePolicy if condition == "unsupported_signature" else LoadingPolicy
    if condition == "unsupported_signature":
        from lerobot.policies.act.modeling_act import ACTPolicy

        stack.enter_context(
            patch.object(IncompatiblePolicy, "predict_action_chunk", ACTPolicy.predict_action_chunk)
        )
    source = directory / "policy"
    source.mkdir()
    save_file({"weight": torch.tensor([2.0])}, source / "model.safetensors")
    reference_support = {"supported": True, "unsupported_signature": False, "unknown_kwargs": None}[condition]
    original_factory = context.create_inference_engine
    if implementation == "fixed":

        def rejecting_factory(config, **kwargs):
            try:
                inspect.signature(kwargs["policy"].predict_action_chunk).bind(
                    object(), inference_delay=0, prev_chunk_left_over=None
                )
            except TypeError as exc:
                raise ReferenceCompatibilityError("RTC signature rejected by test-only reference") from exc
            return original_factory(config, **kwargs)

        stack.enter_context(patch.object(context, "create_inference_engine", side_effect=rejecting_factory))
    error = None
    ctx = None
    try:
        ctx = _assemble(stack, _policy_config(source=source), policy_class, rtc=True)
    except ReferenceCompatibilityError as exc:
        error = {"type": type(exc).__name__, "message": str(exc), "expected_reference_refusal": True}
    runtime_call = None
    worker_failed = False
    native_error_count = 0
    shutdown_propagated = False
    if ctx is not None:
        if condition == "unsupported_signature":
            error_log = stack.enter_context(
                patch.object(rtc_module.logger, "error", wraps=rtc_module.logger.error)
            )
            engine = ctx.policy.inference
            engine.start()
            try:
                engine.notify_observation({"joint.pos": 1.0})
                engine.resume()
                worker_failed = engine._rtc_error.wait(8.0)
                shutdown_propagated = ctx.runtime.shutdown_event.is_set()
            finally:
                engine.stop()
            retry_errors = [
                call for call in error_log.call_args_list if call.args[0] == "RTC inference error (%d/%d): %s"
            ]
            native_error_count = len(retry_errors)
            runtime_call = type(retry_errors[-1].args[-1]).__name__ if retry_errors else "no_worker_error"
        else:
            ctx.policy.policy.predict_action_chunk(
                {"observation.state": torch.tensor([1.0])}, inference_delay=0, prev_chunk_left_over=None
            )
            runtime_call = "returned"
    accepted = ctx is not None
    return (
        {"declared_rtc_support": reference_support, "backend": "rtc"},
        {"kind": "fixture_signature_and_capability_contract", "unsupported_must_be_rejected": True},
        {
            "engine_created": accepted,
            "runtime_call": runtime_call,
            "refused": error is not None,
            "worker_failed": worker_failed,
            "native_error_count": native_error_count,
            "shutdown_propagated": shutdown_propagated,
        },
        reference_support is False,
        reference_support is False and accepted,
        error,
    )


def _compile_case(condition, implementation, directory, stack):
    import lerobot.rollout.context as context

    requested = condition != "compile_disabled"
    backend = "jta_missing_backend" if condition == "compile_failed_backend" else "eager"
    source = directory / "policy"
    source.mkdir()
    save_file({"weight": torch.tensor([2.0])}, source / "model.safetensors")
    original_compile = torch.compile
    attempts = []

    def compile_spy(function, **kwargs):
        effective = dict(kwargs)
        if implementation == "fixed":
            effective.pop("options", None)
        attempt = {"mode": effective.get("mode"), "options": effective.get("options"), "configured": False}
        attempts.append(attempt)
        try:
            compiled = original_compile(function, **effective)
        except Exception as exc:
            attempt["error_type"] = type(exc).__name__
            raise
        attempt["configured"] = True
        return compiled

    stack.enter_context(patch.object(torch, "compile", side_effect=compile_spy))
    original_factory = context.create_inference_engine
    if implementation == "fixed":

        def effective_compile_factory(config, **kwargs):
            kwargs["use_torch_compile"] = bool(attempts and attempts[-1]["configured"])
            return original_factory(config, **kwargs)

        stack.enter_context(
            patch.object(context, "create_inference_engine", side_effect=effective_compile_factory)
        )
    ctx = _assemble(
        stack, _policy_config(source=source), rtc=True, compile_requested=requested, compile_backend=backend
    )
    value = float(ctx.policy.policy.predict_action_chunk({"observation.state": torch.tensor([1.0])}).item())
    configured = bool(attempts and attempts[-1]["configured"])
    downstream = bool(ctx.policy.inference._use_torch_compile)
    return (
        {"compile_requested": requested, "backend": backend},
        {"kind": "compile_configuration_contract", "probe_output": 3.0},
        {
            "attempts": attempts,
            "configured": configured,
            "downstream_compile_flag": downstream,
            "executed_output": value,
            "assembly_completed": True,
        },
        requested,
        requested and not configured and downstream,
        None,
    )


def _local_state_case(condition, implementation, directory, stack):
    import lerobot.processor.pipeline as pipeline

    local = directory / "fixture" / "local"
    local.mkdir(parents=True)
    stack.enter_context(chdir(directory))
    remote = directory / "remote.safetensors"
    save_file(
        {"observation.state.mean": torch.tensor([9.0]), "observation.state.std": torch.tensor([1.0])}, remote
    )
    if condition == "local_present":
        save_file(
            {"observation.state.mean": torch.tensor([3.0]), "observation.state.std": torch.tensor([1.0])},
            local / "state.safetensors",
        )
    step = NormalizerProcessorStep(
        features={"observation.state": PolicyFeature(FeatureType.STATE, (1,))},
        norm_map={FeatureType.STATE: NormalizationMode.MEAN_STD},
        device="cpu",
    )
    pipeline_config = {
        "name": "JTA normalization fixture",
        "steps": [
            {
                "registry_name": "normalizer_processor",
                "config": step.get_config(),
                "state_file": "state.safetensors",
            }
        ],
    }
    config_file = local / "processor.json"
    config_file.write_text(json.dumps(pipeline_config))
    local_source = condition != "remote_source"
    source = "fixture/local" if local_source else "fixture/remote"
    calls = []

    def hub_download(**kwargs):
        calls.append({"source": kwargs["repo_id"], "filename": kwargs["filename"]})
        return str(config_file if kwargs["filename"] == "processor.json" else remote)

    stack.enter_context(patch.object(pipeline, "hf_hub_download", side_effect=hub_download))
    original_load = DataProcessorPipeline._load_step_state.__func__
    if implementation == "fixed":

        def local_only(cls, step, entry, model_id, base_path, hub_kwargs):
            if Path(model_id).exists() and not (base_path / entry["state_file"]).exists():
                raise ReferenceLocalStateError(
                    "Missing local processor state; test-only reference refuses Hub fallback"
                )
            return original_load(cls, step, entry, model_id, base_path, hub_kwargs)

        stack.enter_context(patch.object(DataProcessorPipeline, "_load_step_state", classmethod(local_only)))
    loaded = None
    processed = None
    error = None
    try:
        loaded = DataProcessorPipeline.from_pretrained(source, config_filename="processor.json")
        processed = loaded({"observation.state": torch.tensor([[12.0]])})
    except ReferenceLocalStateError as exc:
        error = {"type": type(exc).__name__, "message": str(exc), "expected_reference_refusal": True}
    value = (
        float(loaded.steps[0].state_dict()["observation.state.mean"].item()) if loaded is not None else None
    )
    return (
        {"source_kind": "local" if local_source else "hub", "state_exists": condition == "local_present"},
        {"kind": "local_source_must_not_fallback", "probe_input": 12.0},
        {
            "hub_calls": calls,
            "state_value": value,
            "processed_value": float(processed["observation.state"].item())
            if processed is not None
            else None,
            "refused": error is not None,
        },
        local_source and condition == "local_missing",
        local_source and bool(calls),
        error,
    )


def _device_case(condition, implementation, directory, stack):
    import safetensors.torch as safe_torch

    requires_cuda = condition != "cpu"
    minimum_devices = 2 if condition in ("cuda_current_1", "explicit_cuda_1") else 1
    if requires_cuda and (not torch.cuda.is_available() or torch.cuda.device_count() < minimum_devices):
        return None
    current_index = 1 if condition == "cuda_current_1" else 0
    requested = "cpu" if not requires_cuda else "cuda:1" if condition == "explicit_cuda_1" else "cuda"
    model_file = directory / "model.safetensors"
    save_file({"weight": torch.tensor([5.0])}, model_file)
    model = LoadingPolicy(_policy_config())
    calls = []
    original_load_file = safe_torch.load_file

    def load_file_spy(filename, device="cpu", **kwargs):
        tensors = original_load_file(filename, device=device, **kwargs)
        calls.append(
            {
                "device_argument": str(device),
                "tensor_devices": sorted({str(t.device) for t in tensors.values()}),
            }
        )
        return tensors

    stack.enter_context(patch.object(safe_torch, "load_file", side_effect=load_file_spy))
    if implementation == "fixed":
        original_loader = LoadingPolicy._load_as_safetensor.__func__

        def resolved_loader(cls, model, filename, map_location, strict):
            concrete = f"cuda:{torch.cuda.current_device()}" if str(map_location) == "cuda" else map_location
            return original_loader(cls, model, filename, concrete, strict)

        stack.enter_context(patch.object(LoadingPolicy, "_load_as_safetensor", classmethod(resolved_loader)))
    device_context = torch.cuda.device(current_index) if requires_cuda else nullcontext()
    with device_context:
        LoadingPolicy._load_as_safetensor(model, str(model_file), requested, strict=True)
    expected = (
        "cpu"
        if not requires_cuda
        else "cuda:1"
        if condition == "explicit_cuda_1"
        else f"cuda:{current_index}"
    )
    actual = calls[-1]["tensor_devices"] if calls else []
    return (
        {"requested_device": requested, "current_cuda_device": current_index if requires_cuda else None},
        {"expected_load_device": expected, "kind": "torch_current_device_contract"},
        {
            "low_level_loads": calls,
            "weight": float(model.weight.item()),
            "tensor_devices": actual,
            "cuda_visible_devices": __import__("os").environ.get("CUDA_VISIBLE_DEVICES"),
        },
        condition == "cuda_current_1",
        actual != [expected],
        None,
    )


def evaluate_case(target_id, inputs, observed, events=()):
    """Independent contract: never reads implementation, activation or infection."""
    if target_id == "LF8":
        calls = observed.get("loader_calls", [])
        if inputs.get("source_kind") == "local":
            return {
                "verdict": "PASS" if not calls else "VIOLATION",
                "reason": "local source does not resolve a Hub revision",
            }
        if not calls:
            return {"verdict": "UNKNOWN", "reason": "no loader call observed"}
        passed = all(call["revision"] == inputs["requested_revision"] for call in calls)
    elif target_id == "LF9":
        if inputs["declared_rtc_support"] is None:
            return {"verdict": "UNKNOWN", "reason": "call shape does not prove RTC semantics"}
        passed = observed["engine_created"] if inputs["declared_rtc_support"] else observed["refused"]
    elif target_id == "LF10":
        passed = observed["configured"] == observed["downstream_compile_flag"]
    elif target_id == "LF11":
        passed = inputs["source_kind"] != "local" or not observed["hub_calls"]
    elif target_id == "LF12":
        expected = inputs["requested_device"]
        if expected == "cuda":
            expected = f"cuda:{inputs['current_cuda_device']}"
        if not observed.get("low_level_loads"):
            return {"verdict": "UNKNOWN", "reason": "no low-level tensor placement observed"}
        passed = observed["tensor_devices"] == [expected]
    else:
        raise ValueError(f"Unknown target: {target_id}")
    return {"verdict": "PASS" if passed else "VIOLATION", "reason": "declared configuration contract"}


def evaluate_events(target_id, inputs, events, public_outcome=None, evidence_status=None):
    """Source-bridge contract using only production facts and public refusal."""
    unknown = {"verdict": "UNKNOWN", "reason": "incomplete production evidence"}
    if evidence_status is not None and not evidence_status.get("complete", False):
        return unknown
    if events and [event["sequence"] for event in events] != list(range(1, len(events) + 1)):
        return unknown
    public_outcome = public_outcome or {}
    facts = {}
    for event in events:
        facts.setdefault(event["kind"], []).append(event["facts"])
    passed = None
    if target_id == "LF8":
        required = (
            "config_load_call",
            "policy_config_load_call",
            "policy_config_resolved",
            "policy_load_requested",
            "policy_load_call",
            "artifact_resolved",
            "processor_state_resolved",
        )
        processor_files = {item["config_filename"] for item in facts.get("processor_load_call", [])}
        if not all(facts.get(kind) for kind in required) or processor_files != {
            "policy_preprocessor.json",
            "policy_postprocessor.json",
        }:
            return unknown
        loads = (
            facts.get("policy_config_load_call", [])
            + facts.get("policy_load_call", [])
            + facts.get("processor_load_call", [])
        )
        if inputs.get("source_kind") == "local":
            passed = True if loads else None
        elif loads:
            passed = all(item["revision_argument"] == inputs["requested_revision"] for item in loads)
    elif target_id == "LF9":
        compatibility = facts.get("rtc_compatibility", [])
        backends = facts.get("backend_created", [])
        refused = public_outcome.get("refused", False)
        if len(facts.get("policy_load_requested", [])) != 1 or len(compatibility) != 1 or len(backends) > 1:
            return unknown
        if not isinstance(refused, bool) or refused and backends:
            return unknown
        if inputs["declared_rtc_support"] is None:
            passed = None
        elif refused:
            passed = inputs["declared_rtc_support"] is False
        elif backends:
            signature_accepts = compatibility[-1].get("accepts_rtc_arguments")
            if inputs["declared_rtc_support"] and not isinstance(signature_accepts, bool):
                return unknown
            passed = signature_accepts if inputs["declared_rtc_support"] else False
    elif target_id == "LF10":
        backends = facts.get("backend_created", [])
        if not facts.get("policy_load_requested") or not backends:
            return unknown
        if inputs["compile_requested"] and (
            not facts.get("compile_attempted")
            or bool(facts.get("compile_configured")) == bool(facts.get("compile_failed"))
        ):
            return unknown
        if backends:
            configured = bool(facts.get("compile_configured"))
            passed = backends[-1]["engine_compile_flag"] == configured
    elif target_id == "LF11":
        if not facts.get("processor_load_call"):
            return unknown
        fallbacks = facts.get("processor_state_hub_call", [])
        resolved = facts.get("processor_state_resolved", [])
        if any(item.get("source_kind") not in ("local", "hub") for item in resolved):
            return unknown
        if any(not isinstance(item.get("local_source"), bool) for item in fallbacks):
            return unknown
        if any(item["source_kind"] == "hub" for item in resolved) and not fallbacks:
            return unknown
        if any(item["local_source"] for item in fallbacks):
            passed = False
        elif facts.get("processor_state_resolved") or public_outcome.get("refused"):
            passed = True
    elif target_id == "LF12":
        # Explicit and implicit device arguments do not witness actual tensor placement.
        return unknown
    else:
        raise ValueError(f"Unknown target: {target_id}")
    return {
        "verdict": "UNKNOWN" if passed is None else "PASS" if passed else "VIOLATION",
        "reason": "production source facts; no test spy or infection label",
    }


def run_case(target_id, condition_id, implementation="bug", observe=True, *, max_events=10000):
    """Execute one condition; retain expected refusal separately from infrastructure errors."""
    if target_id not in CASES or condition_id not in CASES[target_id]:
        raise ValueError(f"Unknown loading case: {target_id}/{condition_id}")
    if implementation not in ("bug", "fixed"):
        raise ValueError(f"Unknown implementation: {implementation}")
    session = None
    if observe:
        from lerobot.utils.jta import JtaSession

        session = JtaSession(max_events=max_events)
    functions = {
        "LF8": _revision_case,
        "LF9": _compatibility_case,
        "LF10": _compile_case,
        "LF11": _local_state_case,
        "LF12": _device_case,
    }
    result = {
        "target_id": target_id,
        "condition_id": condition_id,
        "implementation": implementation,
        "inputs": {},
        "reference": {},
        "observed": {},
        "events": [],
        "execution": False,
        "activation": False,
        "infection": False,
        "alarm": False,
        "decision_stage": "UNKNOWN",
        "error": None,
        "evidence_scope": "development_fixture_on_real_source",
        "reference_release": "test_only_semantic_repair",
    }
    with TemporaryDirectory(prefix="jta-loading-") as tmp, ExitStack() as stack:
        if session is not None:
            stack.enter_context(session)
        output = functions[target_id](condition_id, implementation, Path(tmp), stack)
        if output is None:
            result["error"] = {
                "type": "UnavailableDevice",
                "message": "required CUDA devices are unavailable",
            }
            return result
        inputs, reference, observed, activation, infection, error = output
        snapshot = (
            session.to_dict()
            if session is not None
            else {
                "events": [],
                "complete": False,
                "dropped": 0,
                "errors": 0,
                "attempts": 0,
            }
        )
        events = snapshot.pop("events")
        decision = evaluate_case(target_id, inputs, observed, events)
        source_decision = evaluate_events(
            target_id, inputs, events, {"refused": observed.get("refused", False)}, snapshot
        )
        result.update(
            inputs=inputs,
            reference=reference,
            observed=observed,
            events=events,
            execution=True,
            activation=activation,
            infection=infection,
            error=error,
            decision=decision,
            source_decision=source_decision,
            evidence_status=snapshot,
            alarm=decision["verdict"] == "VIOLATION",
            decision_stage="initialization" if target_id != "LF12" else "weight_deserialization",
        )
    return result
