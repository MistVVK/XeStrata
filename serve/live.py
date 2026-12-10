# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""In-flight request registry for ``POST /v1/answer_now`` live thinking control."""
from __future__ import annotations

import collections
import threading
from typing import Any

FINISHED_KEPT = 1024
STATES = ("queued", "prompt", "thinking", "answering", "finished")


class LiveRequest:
    """State and answer-now signal for one in-flight generation request."""

    def __init__(self, rid: str, session: str | None, client_id: str | None) -> None:
        self.id = rid
        self.session = session
        self.client_id = client_id
        self.state = "queued"
        self.thinking: bool | None = None
        self.answer_now = threading.Event()


class AnswerNowRefused(Exception):
    """Error raised when ``POST /v1/answer_now`` cannot apply to the requested target."""

    def __init__(self, status: int, code: str, message: str, state: str | None = None) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.state = state

    def body(self) -> dict[str, Any]:
        err: dict[str, Any] = {
            "type": "not_found_error" if self.status == 404 else "invalid_request_error",
            "code": self.code,
            "message": str(self),
        }
        if self.state is not None:
            err["state"] = self.state
        return {"error": err}


class LiveRequests:
    """Registry of active requests and recently finished request IDs."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.live: dict[str, LiveRequest] = {}
        self.finished: collections.OrderedDict[str, str] = collections.OrderedDict()

    def open(self, rid: str, session: str | None = None, client_id: str | None = None) -> LiveRequest:
        req = LiveRequest(rid, session, client_id)
        with self.lock:
            self.live[rid] = req
        return req

    def close(self, req: LiveRequest) -> None:
        with self.lock:
            req.state = "finished"
            if self.live.get(req.id) is req:
                del self.live[req.id]
            for key in (req.id, req.client_id):
                if key:
                    self.finished[key] = req.id
                    self.finished.move_to_end(key)
            while len(self.finished) > FINISHED_KEPT:
                self.finished.popitem(last=False)

    def _find(self, request_id: str | None, session: str | None) -> LiveRequest:
        if request_id:
            req = self.live.get(request_id) or next(
                (r for r in reversed(self.live.values()) if r.client_id == request_id), None,
            )
            if req is not None:
                return req
            if request_id in self.finished:
                raise AnswerNowRefused(
                    409, "not_thinking", f"request {self.finished[request_id]} has finished", "finished",
                )
            raise AnswerNowRefused(404, "unknown_request", f"no running or recent request {request_id}")
        req = next((r for r in reversed(self.live.values()) if r.session == session), None)
        if req is None:
            raise AnswerNowRefused(404, "unknown_session", f"no running request in session {session}")
        return req

    def answer_now(self, request_id: str | None = None, session: str | None = None) -> dict[str, str]:
        """Signal an in-flight request to wrap up thinking and transition to its answer."""
        if not request_id and not session:
            raise AnswerNowRefused(
                400, "no_target", "name the request: request_id, or session_id (or a session header)",
            )
        with self.lock:
            req = self._find(request_id, session)
            state = req.state
            if req.thinking is False:
                raise AnswerNowRefused(409, "not_thinking", f"request {req.id} runs with thinking off", state)
            if state not in ("queued", "prompt", "thinking"):
                raise AnswerNowRefused(409, "not_thinking", f"request {req.id} is already {state}", state)
            req.answer_now.set()
        return {"object": "answer_now", "request_id": req.id, "state": state}
