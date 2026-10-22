"""Tests of the observation facility, separate from target defect contracts."""

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError

import pytest

from lerobot.utils.jta import (
    JtaRecorder,
    JtaSession,
    emit,
    get_recorder,
    use_recorder,
)


def test_disabled_has_no_recorder():
    assert get_recorder() is None
    assert emit("unused", "test", unsupported=object()) is None


def test_events_are_copied_immutable_and_json_serializable():
    values = {"names": ["x", "y"], "nested": {"enabled": True}}
    with JtaSession() as session:
        event = emit("sample", "test", metadata=values)
        values["names"].append("z")
        values["nested"]["enabled"] = False
        assert event.facts["metadata"]["names"] == ("x", "y")
        assert event.facts["metadata"]["nested"]["enabled"] is True
        with pytest.raises(TypeError):
            event.facts["metadata"]["nested"]["enabled"] = False
        with pytest.raises(FrozenInstanceError):
            event.kind = "changed"
    assert json.loads(json.dumps(session.to_dict()))["complete"] is True
    assert get_recorder() is None


def test_nested_sessions_and_exceptions_restore_context():
    with JtaSession() as outer:
        with pytest.raises(ValueError, match="application failure"), JtaSession() as inner:
            assert get_recorder() is inner.recorder
            raise ValueError("application failure")
        assert get_recorder() is outer.recorder
    assert get_recorder() is None


def test_overflow_and_bad_payload_are_visible_without_application_failure():
    with JtaSession(max_events=1) as session:
        assert emit("first", "test", value=1) is not None
        assert emit("second", "test", value=2) is None
        assert emit("bad", "test", tensor_like=object()) is None
        assert emit("nonfinite", "test", value=float("nan")) is None
    evidence = session.to_dict()
    assert len(evidence["events"]) == 1
    assert evidence["dropped"] == 1
    assert evidence["errors"] == 2
    assert evidence["complete"] is False


def test_threads_require_explicit_binding_and_preserve_all_events():
    with JtaSession(max_events=500) as session:

        def record_worker(worker):
            assert get_recorder() is None
            with use_recorder(session.recorder):
                for index in range(100):
                    emit("worker", "test", worker=worker, index=index)
            assert get_recorder() is None

        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(record_worker, range(4)))
    events = session.events
    assert len(events) == 400
    assert [event.sequence for event in events] == list(range(1, 401))
    assert len({(event.facts["worker"], event.facts["index"]) for event in events}) == 400
    assert session.recorder.complete


@pytest.mark.parametrize("capacity", [0, -1, True, 1.5])
def test_invalid_capacity(capacity):
    with pytest.raises(ValueError):
        JtaRecorder(capacity)


def test_reentry_cannot_lose_outer_context():
    session = JtaSession()
    with session:
        with pytest.raises(RuntimeError):
            session.__enter__()
        assert get_recorder() is session.recorder
    assert get_recorder() is None
