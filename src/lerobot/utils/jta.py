# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
"""Opt-in, bounded observation of deployment facts; never repairs business state.

Activate a session before constructing the rollout configuration. Worker threads
must explicitly bind the captured recorder using ``use_recorder``. No recorder,
buffer, writer thread or output file is created by importing this module.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass
from threading import Lock, get_ident
from types import MappingProxyType
from typing import Any


def _freeze(value: Any) -> Any:
    """Copy only explicit scalar metadata; tensors must be handled at the caller."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("Event metadata must contain finite floats")
        return value
    if isinstance(value, Mapping):
        if not all(isinstance(key, str) for key in value):
            raise TypeError("Event metadata keys must be strings")
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    raise TypeError(f"Unsupported event metadata type: {type(value).__name__}")


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_plain(item) for item in value]
    return value


@dataclass(frozen=True)
class JtaEvent:
    sequence: int
    kind: str
    component: str
    thread_id: int
    facts: Mapping[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "sequence": self.sequence,
            "kind": self.kind,
            "component": self.component,
            "thread_id": self.thread_id,
            "facts": _plain(self.facts),
        }


class JtaRecorder:
    """Bounded in-memory evidence, with explicit loss and serialization failures.

    This recorder is thread-safe, not lock-free. Call it outside application
    locks. It performs no filesystem I/O, clock reads, GPU work or callbacks.
    """

    def __init__(self, max_events: int = 10000):
        if isinstance(max_events, bool) or not isinstance(max_events, int) or max_events < 1:
            raise ValueError("max_events must be a positive integer")
        self.max_events = max_events
        self._events: list[JtaEvent] = []
        self._lock = Lock()
        self._dropped = 0
        self._errors = 0
        self._attempts = 0

    def record(self, kind: str, component: str, **facts: Any) -> JtaEvent | None:
        try:
            if not isinstance(kind, str) or not kind or not isinstance(component, str) or not component:
                raise ValueError("Event kind and component must be nonempty strings")
            frozen = _freeze(facts)
            with self._lock:
                self._attempts += 1
                if len(self._events) >= self.max_events:
                    self._dropped += 1
                    return None
                event = JtaEvent(self._attempts, kind, component, get_ident(), frozen)
                self._events.append(event)
                return event
        except Exception:
            # Observation failures must not change the application's exception path.
            with self._lock:
                self._errors += 1
            return None

    @property
    def events(self) -> tuple[JtaEvent, ...]:
        with self._lock:
            return tuple(self._events)

    @property
    def dropped(self) -> int:
        with self._lock:
            return self._dropped

    @property
    def errors(self) -> int:
        with self._lock:
            return self._errors

    @property
    def complete(self) -> bool:
        with self._lock:
            return self._dropped == 0 and self._errors == 0

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "schema": "jta.events.v1",
                "events": [event.to_dict() for event in self._events],
                "attempts": self._attempts,
                "dropped": self._dropped,
                "errors": self._errors,
                "complete": self._dropped == 0 and self._errors == 0,
            }


_active: ContextVar[JtaRecorder | None] = ContextVar("lerobot_jta_recorder", default=None)


def get_recorder() -> JtaRecorder | None:
    return _active.get()


def emit(kind: str, component: str, **facts: Any) -> JtaEvent | None:
    recorder = get_recorder()
    return recorder.record(kind, component, **facts) if recorder is not None else None


@contextmanager
def use_recorder(recorder: JtaRecorder | None) -> Iterator[JtaRecorder | None]:
    token = _active.set(recorder)
    try:
        yield recorder
    finally:
        _active.reset(token)


class JtaSession:
    """Explicit activation; use a new session for each independent execution."""

    def __init__(self, max_events: int = 10000, *, recorder: JtaRecorder | None = None):
        self.recorder = recorder if recorder is not None else JtaRecorder(max_events)
        self._token: Token | None = None

    def __enter__(self) -> JtaSession:
        if self._token is not None:
            raise RuntimeError("A JtaSession cannot be entered twice concurrently")
        self._token = _active.set(self.recorder)
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        if self._token is not None:
            _active.reset(self._token)
            self._token = None

    @property
    def events(self) -> tuple[JtaEvent, ...]:
        return self.recorder.events

    def to_dict(self) -> dict[str, Any]:
        return self.recorder.snapshot()
