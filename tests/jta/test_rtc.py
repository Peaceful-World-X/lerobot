"""Contract and observation checks for the registered RTC development cases."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from lerobot.policies.rtc.action_queue import ActionQueue
from lerobot.policies.rtc.configuration_rtc import RTCConfig
from lerobot.rollout.strategies.core import send_next_action
from lerobot.utils.action_interpolator import ActionInterpolator
from lerobot.utils.jta import JtaSession
from tests.jta.rtc_cases import CASES, run_case, sequence_verdict


@pytest.mark.parametrize("condition_id", CASES["LF7"])
@pytest.mark.parametrize("implementation", ("bug", "fixed"))
def test_delay_contract_and_observation_preserve_full_sequence(condition_id, implementation):
    plain = run_case("LF7", condition_id, implementation, observe=False)
    observed = run_case("LF7", condition_id, implementation, observe=True)
    assert plain["execution"] and observed["execution"]
    assert plain["observed"] == observed["observed"]
    assert observed["evidence_status"]["complete"]
    expected_violation = implementation == "bug" and observed["activation"]
    assert observed["alarm"] is expected_violation
    assert observed["infection"] is expected_violation
    if condition_id == "no_index":
        assert observed["bridge_verdict"] == "UNKNOWN"
    else:
        assert observed["bridge_verdict"] == ("VIOLATION" if expected_violation else "PASS")
    assert plain["events"] == []


@pytest.mark.parametrize("condition_id", CASES["LF6"])
@pytest.mark.parametrize("implementation", ("bug", "fixed", "sync"))
def test_state_layout_contract_reaches_robot_and_preserves_actions(condition_id, implementation):
    plain = run_case("LF6", condition_id, implementation, observe=False)
    observed = run_case("LF6", condition_id, implementation, observe=True)
    assert plain["error"] is None and observed["error"] is None
    assert plain["observed"] == observed["observed"]
    assert len(observed["observed"]["received_actions"]) == 12
    expected_violation = (
        implementation == "bug" and "order_0_" not in condition_id and "distinct" in condition_id
    )
    assert observed["alarm"] is expected_violation
    assert observed["infection"] is expected_violation
    assert observed["evidence_status"]["complete"]
    assert observed["action_infection"] is expected_violation
    assert observed["structural_deviation"] is (implementation == "bug" and "order_0_" not in condition_id)
    dispatches = [
        event["facts"]["action"] for event in observed["events"] if event["kind"] == "action.dispatched"
    ]
    assert dispatches == observed["observed"]["received_actions"]
    requests = [event for event in observed["events"] if event["kind"] == "inference.request"]
    assert requests
    if implementation != "sync":
        main_thread = next(
            event["thread_id"] for event in observed["events"] if event["kind"] == "inference.configured"
        )
        assert all(event["thread_id"] != main_thread for event in requests)


def test_contract_detects_corruption_after_the_first_action():
    expected = [[1.0, 2.0], [3.0, 4.0]]
    assert sequence_verdict([[1.0, 2.0], [3.0, 99.0]], expected) == "VIOLATION"
    assert sequence_verdict([[1.0, 2.0]], expected) == "VIOLATION"


def test_dispatch_evidence_uses_processed_command():
    received = []
    ctx = SimpleNamespace(
        policy=SimpleNamespace(inference=SimpleNamespace(get_action=lambda obs: torch.tensor([2.0]))),
        data=SimpleNamespace(dataset_features={}, ordered_action_keys=["joint.pos"]),
        processors=SimpleNamespace(
            robot_action_processor=lambda pair: {"joint.pos": pair[0]["joint.pos"] + 7}
        ),
        hardware=SimpleNamespace(
            robot_wrapper=SimpleNamespace(send_action=lambda action: received.append(dict(action)))
        ),
    )
    with JtaSession() as session:
        returned = send_next_action({}, {}, ctx, ActionInterpolator())
    assert returned == {"joint.pos": 2.0}
    assert received == [{"joint.pos": 9.0}]
    assert session.events[-1].to_dict()["facts"]["action"] == received[0]


def test_queue_origins_survive_append_and_are_unknown_after_unobserved_merge():
    queue = ActionQueue(RTCConfig(enabled=False))
    actions = torch.tensor([[1.0], [2.0]])
    with JtaSession() as session:
        queue.merge(actions, actions, 0, request_id=10)
        queue.get()
        queue.merge(actions, actions, 0, request_id=20)
        for _ in range(3):
            queue.get()
    taken = [event.to_dict()["facts"] for event in session.events if event.kind == "queue.take"]
    assert [(item["request_id"], item["chunk_index"]) for item in taken] == [
        (10, 0),
        (10, 1),
        (20, 0),
        (20, 1),
    ]
    assert len({item["queue_id"] for item in taken}) == 1
    queue.merge(actions, actions, 0)
    with JtaSession() as session:
        queue.get()
    assert session.events[0].facts["request_id"] is None
    assert session.events[0].facts["chunk_index"] is None


def test_dispatch_failure_is_preserved_without_success_evidence():
    def failing_robot(action):
        raise OSError("controlled send failure")

    ctx = SimpleNamespace(
        policy=SimpleNamespace(inference=SimpleNamespace(get_action=lambda obs: torch.tensor([2.0]))),
        data=SimpleNamespace(dataset_features={}, ordered_action_keys=["joint.pos"]),
        processors=SimpleNamespace(robot_action_processor=lambda pair: pair[0]),
        hardware=SimpleNamespace(robot_wrapper=SimpleNamespace(send_action=failing_robot)),
    )
    with JtaSession() as session, pytest.raises(OSError, match="controlled send failure"):
        send_next_action({}, {}, ctx, ActionInterpolator())
    assert [event.kind for event in session.events] == ["action.send_failed"]
    assert session.events[0].facts["confirmation"] == "not_confirmed"


def test_dispatch_evidence_is_captured_before_robot_mutates_command():
    received = []

    def mutating_robot(action):
        received.append(dict(action))
        action["joint.pos"] = 99.0

    ctx = SimpleNamespace(
        policy=SimpleNamespace(inference=SimpleNamespace(get_action=lambda obs: torch.tensor([2.0]))),
        data=SimpleNamespace(dataset_features={}, ordered_action_keys=["joint.pos"]),
        processors=SimpleNamespace(robot_action_processor=lambda pair: dict(pair[0])),
        hardware=SimpleNamespace(robot_wrapper=SimpleNamespace(send_action=mutating_robot)),
    )
    with JtaSession() as session:
        send_next_action({}, {}, ctx, ActionInterpolator())
    assert received == [{"joint.pos": 2.0}]
    assert session.events[-1].to_dict()["facts"]["action"] == received[0]


@pytest.mark.parametrize("original_length,processed_length,delay", [(5, 5, -2), (2, 5, 4), (5, 2, 4)])
def test_queue_metadata_records_actual_cropping_for_edge_lengths(original_length, processed_length, delay):
    original = torch.arange(original_length, dtype=torch.float32).reshape(-1, 1)
    processed = torch.arange(processed_length, dtype=torch.float32).reshape(-1, 1) + 100
    plain = ActionQueue(RTCConfig(enabled=True))
    plain.merge(original, processed, delay, 0)
    queue = ActionQueue(RTCConfig(enabled=True))
    with JtaSession() as session:
        queue.merge(original, processed, delay, 0, request_id=7)
        torch.testing.assert_close(queue.queue, plain.queue, rtol=0, atol=0)
        torch.testing.assert_close(queue.original_queue, plain.original_queue, rtol=0, atol=0)
        received = []
        while (value := queue.get()) is not None:
            received.append(float(value.item()))
    merge = session.events[0].facts
    assert merge["applied_skip"] == processed_length - len(plain.queue)
    assert merge["original_applied_skip"] == original_length - len(plain.original_queue)
    takes = [event.facts for event in session.events if event.kind == "queue.take"]
    assert [item["request_id"] for item in takes] == [7] * len(received)
    assert [item["chunk_index"] for item in takes] == [int(value - 100) for value in received]
