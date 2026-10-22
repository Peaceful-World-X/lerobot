"""Controlled RTC cases using the real queue, inference, processors and dispatch.

The policy network and physical robot are deterministic substitutes. Functional
repair controls live here and never alter the observation-enabled source path.
"""

from __future__ import annotations

import itertools
import logging
import time
from contextlib import nullcontext
from types import SimpleNamespace

import torch

from lerobot.datasets.pipeline_features import aggregate_pipeline_dataset_features, create_initial_features
from lerobot.policies.rtc.action_queue import ActionQueue
from lerobot.policies.rtc.configuration_rtc import RTCConfig
from lerobot.processor import (
    IdentityProcessorStep,
    PolicyProcessorPipeline,
    RenameObservationsProcessorStep,
    make_default_processors,
    policy_action_to_transition,
    transition_to_policy_action,
)
from lerobot.rollout.inference import RTCInferenceConfig, SyncInferenceConfig, create_inference_engine
from lerobot.rollout.robot_wrapper import ThreadSafeRobot
from lerobot.rollout.strategies.core import send_next_action
from lerobot.utils.action_interpolator import ActionInterpolator
from lerobot.utils.feature_utils import hw_to_dataset_features

try:
    from lerobot.utils.jta import JtaSession
except ModuleNotFoundError as exc:
    if exc.name != "lerobot.utils.jta":
        raise
    JtaSession = None


NAMES = ("joint_a.pos", "joint_b.pos", "joint_c.pos")
ORDERS = tuple(itertools.permutations(NAMES))
PATTERNS = {"distinct": (11.0, 23.0, 47.0), "equal": (11.0, 11.0, 11.0)}
CASES = {
    "LF7": [f"consumed_{consumed}_delay_{delay}" for consumed in (0, 1, 2, 5) for delay in (0, 1, 2, 3, 7)]
    + ["no_index", "rtc_disabled"],
    "LF6": [f"order_{index}_{pattern}" for index in range(len(ORDERS)) for pattern in PATTERNS],
}
TARGET_CONDITIONS = CASES


class RepairedQueue(ActionQueue):
    # 独立功能修复对照；观察增强仍执行未经修复的队列语义。
    def _check_and_resolve_delays(self, real_delay, action_index_before_inference=None):
        delay = super()._check_and_resolve_delays(real_delay, action_index_before_inference)
        if action_index_before_inference is None:
            return delay
        return min(max(0, delay), max(0, self.last_index - action_index_before_inference))


class NamedRobot:
    robot_type = "jta_named_state_fixture"
    name = "jta_named_state_fixture"
    is_connected = True

    def __init__(self, values, names=NAMES):
        self.values = dict(zip(names, values, strict=True))
        self.observation_features = dict.fromkeys(names, float)
        self.action_features = dict.fromkeys(names, float)
        self.sent_actions = []

    def get_observation(self):
        return dict(self.values)

    def send_action(self, action):
        self.sent_actions.append(dict(action))
        return dict(action)


class StateEchoPolicy:
    config = SimpleNamespace(use_amp=False)

    def reset(self):
        pass

    def select_action(self, batch):
        return batch["observation.state"].clone()

    def predict_action_chunk(self, batch, **kwargs):
        return batch["observation.state"].unsqueeze(1).repeat(1, 64, 1)


def sequence_verdict(observed, reference):
    # 判据只消费获准输出与独立参考，不读取实现标签或感染真值。
    return "PASS" if observed == reference else "VIOLATION"


def queue_bridge_verdict(events):
    merges = [event for event in events if event["kind"] == "queue.merge"]
    if not merges:
        return "UNKNOWN"
    facts = merges[-1]["facts"]
    if not facts["rtc_enabled"]:
        return "PASS"
    if facts["index_before_inference"] is None:
        return "UNKNOWN"
    consumed = max(0, facts["index_at_merge"] - facts["index_before_inference"])
    return "VIOLATION" if facts["applied_skip"] > consumed else "PASS"


class WarningCapture(logging.Handler):
    def __init__(self):
        super().__init__(logging.WARNING)
        self.messages = []

    def emit(self, record):
        self.messages.append({"logger": record.name, "message": record.getMessage()})


def _delay_case(condition_id, implementation, observe):
    has_index, enabled = condition_id != "no_index", condition_id != "rtc_disabled"
    if condition_id in ("no_index", "rtc_disabled"):
        consumed, delay = 2, 5
    else:
        _, consumed_text, _, delay_text = condition_id.split("_")
        consumed, delay = int(consumed_text), int(delay_text)
    old = [[float(2 * index), float(2 * index + 1)] for index in range(8)]
    new = [[value + 100 for value in row] for row in old]
    queue_class = RepairedQueue if implementation in ("fixed", "repair") else ActionQueue
    queue = queue_class(RTCConfig(enabled=enabled))
    old_tensor, new_tensor = torch.tensor(old), torch.tensor(new)
    names = ("joint_0.pos", "joint_1.pos")
    robot = NamedRobot((0.0, 0.0), names)
    wrapper = ThreadSafeRobot(robot)
    _, action_processor, _ = make_default_processors()
    ctx = SimpleNamespace(
        policy=SimpleNamespace(inference=SimpleNamespace(get_action=lambda obs: queue.get())),
        data=SimpleNamespace(dataset_features={}, ordered_action_keys=list(names)),
        processors=SimpleNamespace(robot_action_processor=action_processor),
        hardware=SimpleNamespace(robot_wrapper=wrapper),
    )
    interpolator = ActionInterpolator(multiplier=1)
    queue.merge(old_tensor, old_tensor, 0, **({"request_id": 1} if observe else {}))
    index_before = queue.get_action_index() if has_index else None
    for _ in range(consumed):
        send_next_action({}, {}, ctx, interpolator)
    received_old = [[action[name] for name in names] for action in robot.sent_actions]
    queue.merge(new_tensor, new_tensor, delay, index_before, **({"request_id": 2} if observe else {}))
    while send_next_action({}, {}, ctx, interpolator) is not None:
        pass
    received_new = [[action[name] for name in names] for action in robot.sent_actions[consumed:]]
    if not enabled:
        reference = old[len(received_old) :] + new
    elif not has_index:
        reference = new[max(0, min(delay, len(new))) :]
    else:
        reference = new[min(delay, len(received_old)) :]
    inputs = {
        "old_actions": old,
        "new_actions": new,
        "consumed": consumed,
        "reported_delay": delay,
        "has_index": has_index,
        "rtc_enabled": enabled,
    }
    observed = {
        "consumed_actions": received_old,
        "new_actions": received_new,
        "received_commands": robot.sent_actions,
    }
    decision = sequence_verdict(received_new, reference)
    return {
        "inputs": inputs,
        "reference": {"new_actions": reference},
        "observed": observed,
        "execution": True,
        "activation": enabled and has_index and delay > consumed,
        "infection": received_new != reference,
        "alarm": decision == "VIOLATION",
        "verdict": decision,
        "decision_stage": "post_robot_dispatch",
        "error": None,
    }


def _state_case(condition_id, implementation):
    _, order_text, pattern = condition_id.split("_")
    target_order = ORDERS[int(order_text)]
    robot = NamedRobot(PATTERNS[pattern])
    wrapper = ThreadSafeRobot(robot)
    rename_map = dict(zip(NAMES, target_order, strict=True))
    teleop, action_processor, observation_processor = make_default_processors()
    observation_processor.steps = [RenameObservationsProcessorStep(rename_map=rename_map)]
    action_features = aggregate_pipeline_dataset_features(
        teleop,
        create_initial_features(action=robot.action_features),
        use_videos=False,
    )
    observation_features = aggregate_pipeline_dataset_features(
        observation_processor,
        create_initial_features(observation=robot.observation_features),
        use_videos=False,
    )
    dataset_features = {**action_features, **observation_features}
    raw_features = hw_to_dataset_features(robot.observation_features, "observation", use_video=False)
    engine_features = observation_features if implementation in ("fixed", "repair") else raw_features
    preprocessor = PolicyProcessorPipeline(steps=[IdentityProcessorStep()])
    postprocessor = PolicyProcessorPipeline(
        steps=[IdentityProcessorStep()],
        to_transition=policy_action_to_transition,
        to_output=transition_to_policy_action,
    )
    config = SyncInferenceConfig() if implementation == "sync" else RTCInferenceConfig(queue_threshold=0)
    engine = create_inference_engine(
        config,
        policy=StateEchoPolicy(),
        preprocessor=preprocessor,
        postprocessor=postprocessor,
        robot_wrapper=wrapper,
        hw_features=engine_features,
        dataset_features=dataset_features,
        ordered_action_keys=list(NAMES),
        task="named-state-contract",
        fps=1.0,
        device="cpu",
    )
    ctx = SimpleNamespace(
        policy=SimpleNamespace(inference=engine),
        data=SimpleNamespace(dataset_features=dataset_features, ordered_action_keys=list(NAMES)),
        processors=SimpleNamespace(robot_action_processor=action_processor),
        hardware=SimpleNamespace(robot_wrapper=wrapper),
    )
    raw = wrapper.get_observation()
    processed = observation_processor(raw)
    count = 12
    expected_action = {name: raw[name] for name in NAMES}
    reference = [dict(expected_action) for _ in range(count)]
    error = None
    worker = None
    try:
        engine.reset()
        engine.start()
        worker = getattr(engine, "_rtc_thread", None)
        engine.notify_observation(processed)
        engine.resume()
        if implementation != "sync":
            deadline = time.monotonic() + 10
            while engine.action_queue.qsize() < count:
                if engine.failed or time.monotonic() >= deadline:
                    raise RuntimeError("RTC did not produce the registered action budget within 10 seconds")
                time.sleep(0.001)
            engine.pause()
        interpolator = ActionInterpolator(multiplier=1)
        for _ in range(count):
            if send_next_action(processed, raw, ctx, interpolator) is None:
                raise RuntimeError("No action reached dispatch within the registered budget")
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    finally:
        engine.stop()
        if worker is not None and worker.is_alive():
            error = "RTC worker remained alive after stop"
    received = robot.sent_actions
    decision = "UNKNOWN" if error else sequence_verdict(received, reference)
    required_names = list(observation_features["observation.state"]["names"])
    actual_names = (
        required_names if implementation == "sync" else list(engine_features["observation.state"]["names"])
    )
    return {
        "inputs": {
            "names": list(NAMES),
            "raw_observation": raw,
            "rename_map": rename_map,
            "action_count": count,
            "engine_state_names": actual_names,
            "required_state_names": required_names,
        },
        "reference": {"received_actions": reference},
        "observed": {"received_actions": received},
        "execution": error is None,
        "activation": target_order != NAMES,
        "infection": None if error else received != reference,
        "action_infection": None if error else received != reference,
        "structural_deviation": actual_names != required_names,
        "alarm": None if error else decision == "VIOLATION",
        "verdict": decision,
        "decision_stage": "post_robot_dispatch",
        "error": error,
    }


def run_case(target_id, condition_id, implementation="bug", observe=True):
    if target_id not in CASES or condition_id not in CASES[target_id]:
        raise ValueError(f"Unregistered case: {target_id}/{condition_id}")
    if implementation not in ("bug", "fixed", "repair", "sync"):
        raise ValueError(f"Unknown implementation: {implementation}")
    if implementation == "sync" and target_id != "LF6":
        raise ValueError("The synchronous reference applies only to LF6")
    if observe and JtaSession is None:
        raise RuntimeError("The selected source has no JTA observation port")
    session = JtaSession() if observe else None
    handler = WarningCapture()
    logger = logging.getLogger("lerobot")
    logger.addHandler(handler)
    try:
        with session if session is not None else nullcontext():
            result = (
                _delay_case(condition_id, implementation, observe)
                if target_id == "LF7"
                else _state_case(condition_id, implementation)
            )
    finally:
        logger.removeHandler(handler)
    result["observed"]["warnings"] = handler.messages
    events = [event.to_dict() for event in session.events] if session is not None else []
    result.update(
        target_id=target_id,
        condition_id=condition_id,
        implementation=implementation,
        observe=observe,
        events=events,
        evidence_status=session.to_dict() if session is not None else None,
    )
    if target_id == "LF7":
        result["bridge_verdict"] = queue_bridge_verdict(events)
    else:
        requests = [event for event in events if event["kind"] == "inference.request"]
        result["structural_verdict"] = (
            "UNKNOWN"
            if not requests
            else "VIOLATION"
            if any(
                event["facts"]["state_names"] != result["inputs"]["required_state_names"]
                for event in requests
            )
            else "PASS"
        )
    return result
