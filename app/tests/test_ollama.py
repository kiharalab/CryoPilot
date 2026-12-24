"""Ollama integration. No daemon, internet, GPU or user model store required."""
import contextlib
import json
import socket
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from app.server import auth, main, model_catalogue, pricing, routes_ollama as runtime, state
from app.server.manifests import build_agent_config, ollama_client as local, provider_for_model
from app.server.processes import ProcessManager


@pytest.fixture
def client(monkeypatch):
    saved = state.store.get_setting("ollama", {})
    state.store.set_setting("ollama", {})
    monkeypatch.setattr(runtime, "_process", None)
    monkeypatch.setattr(runtime, "_download", {})
    monkeypatch.setattr(runtime.cryozeta_bridge, "list_gpus", lambda **kw: [])
    monkeypatch.setattr(local, "api", lambda *a, **kw: pytest.fail("unexpected connection"))
    yield TestClient(main.app, headers={"Authorization": f"Bearer {auth.TOKEN}"})
    state.store.set_setting("ollama", saved)


def test_native_chat_replays_tools_and_images_and_preserves_usage(monkeypatch):
    model = "ollama/gemma4:31b"
    client = local.OllamaClient(dict(port=11000, context=16384, output=512, temperature=0.3,
                                     thinking=True, top_p=0.85, keep_alive=0, cpu=True))
    tool = dict(type="function", name="run_code", description="Execute", parameters={"type": "object"})
    fn = dict(name="run_code", arguments={"code": "print(42)"})
    api = Mock(side_effect=[
        {"capabilities": ["vision", "thinking", "tools"]},
        {"message": {"tool_calls": [{"function": fn}]}, "prompt_eval_count": 100, "eval_count": 7},
        {"message": {"content": "42"}},
    ])
    monkeypatch.setattr(local, "api", api)
    items = [{"role": "developer", "content": "Instructions"}, {"role": "user", "content": [
        {"type": "input_text", "text": "Question"}, {"type": "input_image", "image_url": "data:image/png;base64,Zm9v"},
    ]}]
    response = client.create(model=model, input=items, tools=[tool])
    assert response.usage == {"input_tokens": 100, "output_tokens": 7}
    assert response.model == model
    call, = response.output
    assert json.loads(call["arguments"]) == fn["arguments"]
    port, path, body = api.call_args.args
    assert (port, path, body["model"]) == (11000, "chat", "gemma4:31b")
    assert body["tools"][0]["function"]["name"] == "run_code"
    assert body["messages"][0]["role"] == "system"
    assert body["messages"][1] == {"role": "user", "content": "Question", "images": ["Zm9v"]}
    assert body["options"] == dict(num_ctx=16384, num_predict=512, temperature=0.3, top_p=0.85, num_gpu=0)
    assert body["think"] and not body["truncate"] and body["keep_alive"] == "0m"
    items.extend([call, dict(type="function_call_output", call_id=call["call_id"], output="42")])
    response = client.create(model=model, input=items, max_output_tokens=200, text={"format": {"schema": {"type": "object"}}})
    assert response.output_text == "42"
    body = api.call_args.args[2]
    assert body["messages"][-2]["tool_calls"] == [{"function": fn}]
    assert body["messages"][-1] == {"role": "tool", "tool_name": "run_code", "content": "42"}
    assert body["format"] == {"type": "object"} and body["options"]["num_predict"] == 200
    assert api.call_count == 3
    assert client.compaction()["context_window"] == 16384


def test_cloud_aliases_and_partial_tool_calls_never_execute(monkeypatch):
    api = Mock(side_effect=[
        {"remote_host": "https://example.invalid"}, {"capabilities": ["tools"]},
        {"done_reason": "length", "message": {"tool_calls": [{"function": {}}]}},
    ])
    monkeypatch.setattr(local, "api", api)
    client = local.OllamaClient()
    with pytest.raises(ValueError, match="Cloud"):
        client.create(model="alias", input=[])
    assert api.call_count == 1
    with pytest.raises(RuntimeError, match="output limit"):
        client.create(model="qwen4", input=[])
    with pytest.raises(ValueError, match="inline"):
        local.messages_for([{"role": "user", "content": [{"type": "input_image", "image_url": "https://example.invalid"}]}])


def test_stream_counts_tokens_and_keeps_tools_and_final_usage(monkeypatch):
    client = local.OllamaClient()
    client.capabilities["gemma4"] = ["tools"]
    samples = []
    client.on_progress = lambda rate, active: samples.append((rate, active))
    fn = {"name": "run_code", "arguments": {"code": "print(42)"}}
    frames = [
        {"logprobs": [{}], "message": {"thinking": "private"}},
        {"logprobs": [{}, {}], "message": {"content": "hello "}},
        {"logprobs": [{}], "message": {"content": "world", "tool_calls": [{"function": fn}]}},
        {"done": True, "eval_count": 6, "eval_duration": 500_000_000, "prompt_eval_count": 19,
         "message": {"tool_calls": [{"function": fn}]}},
    ]
    response = Mock(is_success=True)
    response.iter_lines.return_value = map(json.dumps, frames)
    stream = Mock(return_value=contextlib.nullcontext(response))
    monkeypatch.setattr(local.httpx, "stream", stream)
    monkeypatch.setattr(local, "monotonic", Mock(side_effect=[20, 20.2, 20.5]))
    reply = client.create(model="ollama/gemma4", input=[])
    body = stream.call_args.kwargs["json"]
    assert body["stream"] and body["logprobs"]
    assert samples == [(None, True), (6, True), (12, False)]
    assert reply.output_text == "hello world"
    assert [item.get("name") for item in reply.output] == [None, "run_code", "run_code"]
    assert reply.usage == {"input_tokens": 19, "output_tokens": 6}
    assert reply.tokens_per_second == 12


@pytest.mark.parametrize("tail", [[], ['{"error":"disconnected"}'], ["{"]])
def test_incomplete_stream_discards_partial_tools_and_clears_speed(monkeypatch, tail):
    response = Mock(is_success=True)
    response.iter_lines.return_value = ['{"message":{"tool_calls":[{}]}}', *tail]
    monkeypatch.setattr(local.httpx, "stream", lambda *a, **kw: contextlib.nullcontext(response))
    client = local.OllamaClient()
    client.capabilities["gemma4"] = ["tools"]
    client.on_progress = Mock()
    with pytest.raises(RuntimeError):
        client.create(model="gemma4", input=[])
    client.on_progress.assert_called_with(None, False)


def test_metrics_are_scoped_to_one_session_and_one_loaded_model(client, monkeypatch):
    session = {"config": {"model": "ollama/gemma4"}}
    proc = SimpleNamespace(alive=True, local_speed={"tokens_per_second": 42, "generating": True})
    monkeypatch.setattr(runtime, "require_session", lambda _: session)
    monkeypatch.setattr(runtime.processes, "get", lambda sid: proc if sid == "active" else None)
    monkeypatch.setattr(runtime, "_runner_memory", lambda *args: None)
    other = {"name": "gemma4:31b", "size": 30, "size_vram": 30}
    model = {"name": "gemma4:latest", "size": 10, "size_vram": 7, "context_length": 4096}
    api = Mock(return_value={"models": [other, model]})
    monkeypatch.setattr(local, "api", api)
    active = client.get("/api/ollama/metrics/active").json()
    api.assert_called_once_with(11434, "ps", timeout=2)
    assert active["size_vram"] == 7 and active["size"] == 10 and not active["measured"]
    assert active["tokens_per_second"] == 42 and active["generating"]
    idle = client.get("/api/ollama/metrics/idle").json()
    assert idle["tokens_per_second"] is None and not idle["generating"] and idle["loaded"]
    proc.alive = False
    api.return_value = {"models": [other]}
    assert client.get("/api/ollama/metrics/active").json() == dict(loaded=False, generating=False, tokens_per_second=None)
    api.side_effect = RuntimeError("offline")
    assert client.get("/api/ollama/metrics/active").json()["loaded"] is None
    session["config"] = {"agent": {"provider": "openai", "model": "gpt-5"}}
    assert client.get("/api/ollama/metrics/active").status_code == 404


def test_nvidia_memory_counts_only_matching_runner_across_gpus(tmp_path, monkeypatch):
    models = tmp_path / "models"
    manifest = models / "manifests/registry.ollama.ai/library/gemma4/31b"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(json.dumps({"layers": [{"mediaType": "application/vnd.ollama.image.model", "digest": "sha256:abc"}]}))
    proc = tmp_path / "proc"
    for pid, parent, blob in [(50, 10, "abc"), (51, 10, "xyz"), (52, 11, "abc")]:
        runner = proc / str(pid)
        runner.mkdir(parents=True)
        (runner / "comm").write_text("llama-server")
        (runner / "status").write_text(f"PPid:\t{parent}\nVmRSS:\t1234 kB\n")
        (runner / "cmdline").write_bytes(f"llama-server\0--model\0{models}/blobs/sha256-{blob}\0".encode())
    monkeypatch.setattr(runtime, "Path", lambda path: proc if path == "/proc" else Path(path))
    monkeypatch.setattr(runtime, "_process", SimpleNamespace(pid=10))
    monkeypatch.setattr(runtime.shutil, "which", lambda _: "/bin/nvidia-smi")
    query = Mock(return_value="50, 10\n51, 5555\n52, 9999\n50, 20\n53, [N/A]\n")
    monkeypatch.setattr(runtime.subprocess, "check_output", query)
    cfg = local.Options(managed=True, models_dir=str(models))
    assert runtime._runner_memory(cfg, "gemma4:31b") == dict(size_vram=30 * 2**20, rss=1234 * 1024, measured=True)
    cfg.managed = False
    assert runtime._runner_memory(cfg, "gemma4:31b") is None  # Ambiguous external servers.
    query.side_effect = OSError()
    assert runtime._runner_memory(cfg, "gemma4:31b") is None


@pytest.mark.parametrize("tag", ["../escape", "gemma4:cloud", "qwen4:large-cloud", "https://host/", "", "x y"])
def test_bad_tags_are_rejected(client, tag):
    with pytest.raises(ValueError):
        model_catalogue.validate(["ollama/" + tag])
    assert client.post("/api/ollama/pull", params={"model": tag}).status_code == 422


def test_ollama_is_local_for_both_agents_and_keyless(client, monkeypatch):
    model = "ollama/qwen4:latest"
    assert provider_for_model(model) == "ollama"
    assert build_agent_config(dict(provider="openai", model=model, reasoning_effort="high")) == dict(provider="ollama", model=model)
    assert model_catalogue.validate([model, model]) == [model]
    assert pricing.estimate(model, dict(input_tokens=1000, output_tokens=200)) == 0
    assert client.put("/api/ollama", json={"port": 11435, "context": 49152}).status_code == 200
    monkeypatch.setenv("OPENAI_API_KEY", "host-secret")
    monkeypatch.setenv("CRYOPILOT_OLLAMA", "stale")
    for agent in ("modeling", "reconstruction"):
        env = state.processes._base_env(state.driver_env(agent, provider="ollama"))
        cfg = json.loads(env["CRYOPILOT_OLLAMA"])
        assert cfg["port"] == 11435 and cfg["context"] == 49152
        assert not {"OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY"} & env.keys()
    assert "CRYOPILOT_OLLAMA" not in state.processes._base_env({})


def test_only_loopback_and_sane_budgets(client):
    for invalid in ({"host": "remote"}, {"port": 80}, {"context": 4096, "output": 4096},
                    {"temperature": -1}, {"top_p": 2}, {"gpus": [0]}, {"managed": True, "cpu": True, "gpus": [0]}):
        assert client.put("/api/ollama", json=invalid).status_code == 422
    assert runtime.settings().port == 11434


def test_model_picker_checks_capabilities_without_inference(client, monkeypatch):
    api = Mock(side_effect=[{"capabilities": ["completion", "tools"]}, {"capabilities": ["completion"]},
                            {"remote_host": "example.invalid"}])
    monkeypatch.setattr(local, "api", api)
    assert client.post("/api/ollama/check?model=qwen4").is_success
    assert client.post("/api/ollama/check?model=base").status_code == 422
    assert not client.post("/api/ollama/check?model=alias").is_success
    assert [call.args[1] for call in api.call_args_list] == ["show"] * 3


@pytest.mark.parametrize("name,value,verified", [("check_number", 42, True), ("check_number", 43, False), ("run_code", 42, False)])
def test_model_test_verifies_only_the_requested_tool(client, monkeypatch, name, value, verified):
    api = Mock(side_effect=[
        {"capabilities": ["completion", "tools", "vision"]},
        {"message": {"tool_calls": [{"function": {"name": name, "arguments": {"value": value}}}]},
         "eval_count": 24, "eval_duration": 500_000_000},
    ])
    monkeypatch.setattr(local, "api", api)
    result = client.post("/api/ollama/test?model=muse-glimmer-1.5:latest").json()
    assert result["tool_verified"] is verified and result["tokens_per_second"] == 48
    assert api.call_args.args[2]["tools"][0]["function"]["name"] == "check_number"
    assert api.call_count == 2


def test_managed_server_owns_its_process_and_respects_gpu_visibility(client, monkeypatch, tmp_path):
    monkeypatch.setattr(runtime, "APP_HOME", tmp_path)
    monkeypatch.setattr(runtime, "executable", lambda: "/bin/ollama")
    monkeypatch.setattr(runtime.subprocess, "check_output", lambda *a, **kw: "0, GPU-A\n2, GPU-C\n")
    launch = Mock()
    launch.return_value.poll.return_value = None
    monkeypatch.setattr(runtime.subprocess, "Popen", launch)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.delenv("OLLAMA_MAX_LOADED_MODELS", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "private")
    with socket.socket() as port:
        port.bind(("127.0.0.1", 0))
        cfg = dict(managed=True, gpus=[2], port=port.getsockname()[1])
    assert client.put("/api/ollama", json=cfg).status_code == 422
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    assert client.put("/api/ollama", json=cfg).is_success
    assert client.post("/api/ollama/start").is_success
    env = launch.call_args.kwargs["env"]
    assert env["CUDA_VISIBLE_DEVICES"] == "GPU-C"
    assert "OLLAMA_MAX_LOADED_MODELS" not in env
    assert env["OLLAMA_NO_CLOUD"] == "1" and env["OLLAMA_HOST"] == f"127.0.0.1:{cfg['port']}"
    assert "OPENAI_API_KEY" not in env
    assert client.put("/api/ollama", json={"managed": False}).status_code == 409
    assert client.post("/api/ollama/stop").is_success
    assert client.post("/api/ollama/stop").is_success
    launch.return_value.terminate.assert_called_once()


def test_idle_drivers_allow_changes_and_active_local_turns_block_them(client, monkeypatch):
    manager = ProcessManager(on_event=Mock(), on_log=Mock())
    monkeypatch.setattr(runtime, "processes", manager)
    proc = SimpleNamespace(session_id="x", alive=True, ollama="{}", state="idle", message_waiting=False)
    manager._register(proc)
    assert client.put("/api/ollama", json={}).is_success
    proc.message_waiting = True
    for action in ("unload", "stop", "test", "pull"):
        assert client.post("/api/ollama/" + action, params={"model": "gemma4"}).status_code == 409
    proc.ollama = None
    assert client.put("/api/ollama", json={}).is_success


def test_discovery_hides_cloud_models_and_never_owns_an_external_server(client, monkeypatch):
    info = Mock(side_effect=[
        {"version": "test"},
        {"models": [{"name": "gemma4:31b"}, {"name": "qwen4:cloud"}, {"name": "alias", "remote_host": "example.invalid"}]},
        {"models": []},
    ])
    monkeypatch.setattr(local, "api", info)
    result = client.get("/api/ollama").json()
    assert result["version"] == "test" and not result["running"]
    assert result["models"] == [{"name": "gemma4:31b"}]
    assert client.post("/api/ollama/stop").is_success
    assert info.call_count == 3
    assert client.post("/api/ollama/start").status_code == 409


def test_occupied_port_and_missing_model_directory(client, monkeypatch, tmp_path):
    monkeypatch.setattr(runtime, "executable", lambda: "/bin/ollama")
    cfg = dict(managed=True, models_dir=str(tmp_path / "missing"))
    assert client.put("/api/ollama", json=cfg).status_code == 422
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        cfg.update(port=sock.getsockname()[1], models_dir=str(tmp_path))
        assert client.put("/api/ollama", json=cfg).is_success
        assert client.post("/api/ollama/start").status_code == 409


def test_pull_stream_progress_cancellation_and_errors(client, monkeypatch):
    import threading

    monkeypatch.setattr(runtime, "_cancel", threading.Event())
    def progress():
        yield '{"status":"pulling","completed":100,"total":200}'
        assert runtime._download["completed"] == 100 and runtime._download["active"]
        yield '{"status":"success"}'

    response = Mock(is_success=True)
    response.iter_lines.side_effect = [progress(), ['{"error":"unknown model"}'], [], ['{"status":"pulling"}']]
    monkeypatch.setattr(runtime.httpx, "stream", lambda *a, **kw: contextlib.nullcontext(response))
    runtime._pull(11434, "qwen4")
    assert runtime._download == dict(status="Downloaded", model="qwen4")
    runtime._pull(11434, "missing")
    assert runtime._download["error"] == "unknown model"
    runtime._pull(11434, "partial")
    assert "interrupted" in runtime._download["error"]
    assert client.post("/api/ollama/cancel").is_success
    runtime._pull(11434, "cancelled")
    assert runtime._download["status"] == "Cancelled"


def test_storage_errors_point_to_the_model_directory(monkeypatch):
    response = Mock(is_success=False, status_code=500)
    response.json.return_value = {"error": "mmap failed: No such device"}
    request = Mock(return_value=response)
    monkeypatch.setattr(local.httpx, "request", request)
    with pytest.raises(RuntimeError, match="model directory on local storage"):
        local.api(11435, "chat", {"model": "gemma4"})
    assert request.call_args.args == ("POST", "http://127.0.0.1:11435/api/chat")
    assert request.call_args.kwargs["trust_env"] is False


def test_waiting_driver_restarts_managed_ollama_but_never_follows_a_port_change(client, monkeypatch):
    assert client.put("/api/ollama", json={"managed": True}).is_success
    start = Mock()
    monkeypatch.setattr(runtime, "_start", start)
    monkeypatch.setattr(runtime, "running", lambda: True)
    monkeypatch.setattr(local, "api", lambda *args, **kwargs: {"version": "test"})
    proc = SimpleNamespace(alive=True, ollama=json.dumps({"port": 11434}))
    monkeypatch.setattr(main.processes, "get", lambda _: proc)
    assert main._driver_ready("idle")
    start.assert_called_once()
    proc.ollama = json.dumps({"port": 11435})
    with pytest.raises(main.HTTPException) as caught:
        main._driver_ready("idle")
    assert caught.value.status_code == 409 and start.call_count == 1
