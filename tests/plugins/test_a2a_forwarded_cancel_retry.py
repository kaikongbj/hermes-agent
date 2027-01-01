"""A2A forwarded tasks: a resend stays a retry after the process-local id memory forgot it
(andrexibiza 5480715949 P2c)."""
from gateway.config import PlatformConfig
from plugins.platforms.a2a import protocol
from plugins.platforms.a2a.adapter import A2AAdapter


def _adapter():
    adapter = A2AAdapter(PlatformConfig(enabled=True, extra={"agents": {"dev": {"profile": "dev", "tenant": "dev"}}}))
    return adapter, adapter._agents["dev"]


def test_a_resend_evicted_from_the_process_memory_is_still_a_retry(monkeypatch):
    monkeypatch.setenv("A2A_MAX_PINGPONG_TURNS", "2")
    adapter, agent = _adapter()
    adapter._MAX_FORWARDED_INPUTS = 1
    seen = []

    def forward(agent_arg, peer, context_id, framed_text, *, input_id):
        seen.append(input_id)
        return "owner reply", protocol.STATE_COMPLETED

    adapter._forward_to_profile = forward  # type: ignore[method-assign]
    first = protocol.text_message(protocol.ROLE_USER, "first", context_id="ctx-evict")
    other = protocol.text_message(protocol.ROLE_USER, "other", context_id="ctx-elsewhere")
    adapter._prepare_task({"tenant": "dev", "message": dict(first)}, "peer-x", agent=agent)
    adapter._prepare_task({"tenant": "dev", "message": other}, "peer-x", agent=agent)  # evicts "first"
    for _ in range(3):
        task, _ = adapter._prepare_task({"tenant": "dev", "message": dict(first)}, "peer-x", agent=agent)
        assert task["status"]["state"] == protocol.STATE_COMPLETED
    assert len({seen[0], *seen[2:]}) == 1
    log = protocol.load_conversation("ctx-evict", limit=0)
    assert [entry["role"] for entry in log].count("user") == 1
    # The resends never spent the context's turn budget: the next distinct message is turn 2.
    assert adapter._turns.track("ctx-evict") == 2

def test_local_route_deduplicates_message_id_without_context_id(monkeypatch):
    import asyncio
    from concurrent.futures import Future

    adapter = A2AAdapter(PlatformConfig(enabled=True, extra={}))
    adapter._loop = object()
    adapter._message_handler = object()
    dispatched = []

    def schedule(coro, loop):
        coro.close()
        dispatched.append(True)
        return Future()

    monkeypatch.setattr(asyncio, "run_coroutine_threadsafe", schedule)
    message = protocol.text_message(protocol.ROLE_USER, "hello")
    first, pending = adapter._prepare_task({"message": dict(message)}, "peer-local")
    assert first is None
    assert pending is not None
    duplicate, duplicate_pending = adapter._prepare_task({"message": dict(message)}, "peer-local")
    assert duplicate_pending is None
    assert duplicate["id"] == pending["task_id"]
    assert duplicate["contextId"] == pending["context_id"]
    assert len(dispatched) == 1


def test_duplicate_after_restart_reuses_original_task_id(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    adapter, agent = _adapter()
    seen = []

    def forward(agent_arg, peer, context_id, framed_text, *, input_id):
        seen.append(input_id)
        return "owner reply", protocol.STATE_COMPLETED

    adapter._forward_to_profile = forward  # type: ignore[method-assign]
    message = protocol.text_message(protocol.ROLE_USER, "hello", context_id="ctx-restart")
    first, _ = adapter._prepare_task({"tenant": "dev", "message": dict(message)}, "peer-x", agent=agent)
    original_id = first["id"]

    restarted, restarted_agent = _adapter()
    restarted._forward_to_profile = lambda *a, **k: (_ for _ in ()).throw(AssertionError("duplicate was re-executed"))
    duplicate, pending = restarted._prepare_task({"tenant": "dev", "message": dict(message)}, "peer-x", agent=restarted_agent)
    assert pending is None
    assert duplicate["id"] == original_id
    assert duplicate["status"]["state"] == protocol.STATE_COMPLETED
    assert protocol.extract_text(duplicate["status"]["message"]) == "owner reply"
    assert len(seen) == 1
