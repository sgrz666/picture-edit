import base64
from collections import deque
import json
from pathlib import Path
import sys

import pytest
import requests

from src.pose_control.qwen21_semantic_rl.config import JudgeConfigSpec
from src.pose_control.qwen21_semantic_rl.judge.backends import (
    BackendError,
    DeepSeekBackend,
    JudgeReply,
    LocalQwenVLBackend,
    MockJudge,
    OpenAICompatibleBackend,
    make_backend,
)


_SCHEMA = {
    "type": "object",
    "properties": {"ok": {"type": "boolean"}},
    "required": ["ok"],
    "additionalProperties": False,
}
_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+a7ioAAAAASUVORK5CYII="
)
_CALL = {"prompt": "Judge the edit", "images": [("candidate", _PNG)], "schema_name": "score", "schema": _SCHEMA}
_PRIVATE = "fixture-provider-private-text"


class _Transport(requests.adapters.BaseAdapter):
    def __init__(self, *responses):
        self.responses = deque(responses)
        self.calls = []

    def send(self, request, **kwargs):
        self.calls.append((request, kwargs))
        value = self.responses.popleft()
        if isinstance(value, Exception):
            raise value
        status, body, headers = value
        response = requests.Response()
        response.status_code = status
        response.url = request.url
        response.request = request
        response._content = body if isinstance(body, bytes) else json.dumps(body).encode("utf-8")
        response.headers.update(headers)
        return response

    def close(self):
        pass


@pytest.fixture(autouse=True)
def _isolate_environment(monkeypatch, tmp_path):
    for name in ("DEEPSEEK_API_KEY", "OPENAI_COMPATIBLE_API_KEY"):
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(f"{name}_FILE", raising=False)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))

    def deny_network(*args, **kwargs):
        pytest.fail("Judge tests must not make network requests")

    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", deny_network)


def _response(content='{"ok":true}', *, usage=None, finish_reason="stop"):
    return {
        "model": "deepseek-flash",
        "choices": [{
            "finish_reason": finish_reason,
            "message": {"content": content, "reasoning_content": _PRIVATE},
            "logprobs": {
                "content": [{
                    "token": "{", "logprob": -0.2, "bytes": [123],
                    "reasoning_content": _PRIVATE,
                    "top_logprobs": [{"token": "{", "logprob": -0.2, "metadata": _PRIVATE}],
                }],
                "reasoning_content": [{"token": _PRIVATE, "logprob": -0.1}],
            },
        }],
        "usage": usage or {},
    }


def _deepseek(**overrides):
    return JudgeConfigSpec(**{**dict(backend="deepseek",model="deepseek-flash",base_url="https://api.deepseek.com",
                                     logprobs=True, reasoning_effort="low",timeout_s=120.0),**overrides})


def test_factory_retains_explicit_deepseek_flash():
    backend = make_backend(_deepseek())
    assert isinstance(backend, DeepSeekBackend)
    assert backend.model == "deepseek-flash"
    assert backend.revision == "DeepSeek-V4.1-Flash-1017"
    assert backend.paid


def test_deepseek_sends_labeled_png_and_strict_schema(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "fixture-deepseek-key")
    monkeypatch.setenv("HTTPS_PROXY", "http://localhost:59999")
    cfg = _deepseek(timeout_s=25, connect_timeout_s=3, max_tokens=4096, model_revision="fixture-pinned-revision")
    usage = {
        "prompt_tokens": 20,
        "completion_tokens": 8,
        "total_tokens": 28,
        "prompt_cache_hit_tokens": 4,
        "prompt_cache_miss_tokens": 16,
    }
    transport = _Transport((200, _response(usage={**usage, "extra": _PRIVATE}), {}))
    backend = DeepSeekBackend(cfg, transport=transport)

    reply = backend.complete(**_CALL)

    request, options = transport.calls[0]
    assert request.url == "https://api.deepseek.com/chat/completions"
    assert request.headers["Authorization"] == "Bearer fixture-deepseek-key"
    assert options["timeout"] == (3, 25)
    assert not options["proxies"]
    body = json.loads(request.body)
    assert body["messages"] == [{"role": "user", "content": [
        {"type": "text", "text": "Judge the edit"},
        {"type": "text", "text": "candidate"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(_PNG).decode()}},
    ]}]
    assert body["response_format"] == {
        "type": "json_schema",
        "json_schema": {"name": "score", "schema": _SCHEMA, "strict": True},
    }
    assert body["reasoning_effort"] == "low"
    assert body["model"] == "deepseek-flash"
    assert body["max_tokens"] == 4096
    assert body["logprobs"] is True and body["top_logprobs"] == 5
    assert backend.revision == "fixture-pinned-revision"
    assert reply.text == '{"ok":true}'
    assert reply.model == "deepseek-flash"
    assert reply.usage == usage
    assert list(reply.logprobs) == [{
        "token": "{", "logprob": -0.2, "bytes": [123],
        "top_logprobs": [{"token": "{", "logprob": -0.2}],
    }]
    assert _PRIVATE not in repr(reply)


def test_deepseek_json_object_mode_includes_schema(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "fixture-env")
    transport = _Transport((200, _response(), {}))
    DeepSeekBackend(_deepseek(use_json_schema=False), transport=transport).complete(**_CALL)
    body = json.loads(transport.calls[0][0].body)
    prompt = body["messages"][0]["content"][0]["text"]
    assert body["response_format"] == {"type": "json_object"}
    assert "JSON" in prompt and '"additionalProperties":false' in prompt


def test_deepseek_credential_precedence(monkeypatch, tmp_path):
    fallback = tmp_path / ".secrets" / "deepseek_api_key"
    fallback.parent.mkdir()
    fallback.write_text("fixture-home-file\n", encoding="utf-8")
    explicit = tmp_path / "override"
    explicit.write_text("fixture-explicit-file\n", encoding="utf-8")
    monkeypatch.setenv("DEEPSEEK_API_KEY_FILE", str(explicit))
    monkeypatch.setenv("DEEPSEEK_API_KEY", "  fixture-env\n")
    transport = _Transport(*[(200, _response(), {})] * 3)
    backend = DeepSeekBackend(_deepseek(), transport=transport)

    backend.complete(**_CALL)
    monkeypatch.delenv("DEEPSEEK_API_KEY")
    backend.complete(**_CALL)
    monkeypatch.delenv("DEEPSEEK_API_KEY_FILE")
    backend.complete(**_CALL)

    assert [r.headers["Authorization"] for r, _ in transport.calls] == [
        "Bearer fixture-env", "Bearer fixture-explicit-file", "Bearer fixture-home-file",
    ]


def test_deepseek_env_key_does_not_need_a_home_directory(monkeypatch):
    def unavailable_home(cls):
        raise RuntimeError(_PRIVATE)

    monkeypatch.setenv("DEEPSEEK_API_KEY", "fixture-env")
    monkeypatch.setattr(Path, "home", classmethod(unavailable_home))
    transport = _Transport((200, _response(), {}))
    DeepSeekBackend(_deepseek(), transport=transport).complete(**_CALL)

    assert transport.calls[0][0].headers["Authorization"] == "Bearer fixture-env"


@pytest.mark.parametrize("overrides", [
    {"base_url": "https://api.deepseek.com.evil.invalid"},
    {"base_url": "http://api.deepseek.com"},
    {"base_url": "https://fixture@api.deepseek.com"},
    {"base_url": "https://api.deepseek.com:444"},
    {"model": "deepseek-v4-pro"},
    {"max_tokens": 3071},
])
def test_deepseek_denies_invalid_model_origin_or_token_cap(overrides):
    transport = _Transport()
    with pytest.raises(BackendError) as error:
        DeepSeekBackend(_deepseek(**overrides), transport=transport).complete(**_CALL)
    assert not error.value.may_have_billed
    assert not transport.calls


def test_redirect_does_not_resend_the_request(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "fixture-env")
    transport = _Transport((307, _PRIVATE.encode(), {"Location": "https://elsewhere.invalid/inference"}))
    with pytest.raises(BackendError, match="http_307") as error:
        DeepSeekBackend(_deepseek(), transport=transport).complete(**_CALL)
    assert len(transport.calls) == 1
    assert not error.value.retryable
    assert not error.value.may_have_billed
    assert "elsewhere" not in str(error.value)
    assert _PRIVATE not in str(error.value)


@pytest.mark.parametrize(("status", "retryable", "may_have_billed"), [
    (401, False, False),
    (408, True, True),
    (429, True, False),
    (503, True, True),
])
def test_http_error_is_sanitized(monkeypatch, status, retryable, may_have_billed):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "fixture-env")
    transport = _Transport((status, {"error": {"message": _PRIVATE}}, {"X-Debug": _PRIVATE}))
    with pytest.raises(BackendError, match=f"http_{status}") as error:
        DeepSeekBackend(_deepseek(), transport=transport).complete(**_CALL)
    assert error.value.retryable is retryable
    assert error.value.may_have_billed is may_have_billed
    assert _PRIVATE not in str(error.value)


@pytest.mark.parametrize(("exception", "code", "may_have_billed"), [
    (requests.exceptions.ConnectTimeout, "connect_timeout", False),
    (requests.exceptions.ReadTimeout, "read_timeout", True),
])
def test_timeout_exposes_only_the_transport_code(monkeypatch, exception, code, may_have_billed):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "fixture-env")
    transport = _Transport(exception(_PRIVATE))
    with pytest.raises(BackendError, match=code) as error:
        DeepSeekBackend(_deepseek(), transport=transport).complete(**_CALL)
    assert error.value.retryable
    assert error.value.may_have_billed is may_have_billed
    assert error.value.__context__ is None
    assert _PRIVATE not in str(error.value)


@pytest.mark.parametrize(("choices", "code"), [([], "invalid_response"), ([{"message": {"content": "  "}}], "empty_response")])
def test_rejected_completion_retains_only_official_usage(monkeypatch, choices, code):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "fixture-env")
    body = {"choices": choices, "usage": {
        "prompt_tokens": 11,
        "completion_tokens": 5,
        "total_tokens": 16,
        "prompt_cache_hit_tokens": True,
        "prompt_cache_miss_tokens": -1,
        "nested": {"data": _PRIVATE},
    }}
    transport = _Transport((200, body, {}))
    with pytest.raises(BackendError, match=code) as error:
        DeepSeekBackend(_deepseek(), transport=transport).complete(**_CALL)
    assert error.value.may_have_billed
    assert error.value.usage == {"prompt_tokens": 11, "completion_tokens": 5, "total_tokens": 16}


def test_openai_compatible_never_reads_deepseek_credentials(monkeypatch, tmp_path):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "fixture-deepseek")
    transport = _Transport((200, _response(), {}))
    config = JudgeConfigSpec(model="fixture-model", base_url="https://judge.invalid/v1")
    backend = OpenAICompatibleBackend(config, transport=transport)
    assert backend.paid
    with pytest.raises(BackendError) as error:
        backend.complete(**_CALL)
    assert not error.value.may_have_billed
    assert not transport.calls

    compatible = tmp_path / "compatible"
    compatible.write_text("fixture-compatible\n", encoding="utf-8")
    monkeypatch.setenv("OPENAI_COMPATIBLE_API_KEY_FILE", str(compatible))
    backend.complete(**_CALL)
    request, _ = transport.calls[0]
    assert request.url == "https://judge.invalid/v1/chat/completions"
    assert request.headers["Authorization"] == "Bearer fixture-compatible"
    assert "reasoning_effort" not in json.loads(request.body)


@pytest.mark.parametrize("base_url", ["http://127.0.0.1:60000/v1", "http://[::1]:60000/v1"])
def test_openai_compatible_can_use_local_http_without_a_key(base_url):
    transport = _Transport((200, _response(), {}))
    config = JudgeConfigSpec(model="fixture-model", base_url=base_url)
    OpenAICompatibleBackend(config, transport=transport).complete(**_CALL)
    assert "Authorization" not in transport.calls[0][0].headers


@pytest.mark.parametrize("base_url", [
    "http://localhost.judge.invalid/v1",
    "https://judge.invalid/v1?credential=private",
    "https://private@judge.invalid/v1",
])
def test_openai_compatible_rejects_insecure_base_urls(base_url):
    config = JudgeConfigSpec(model="fixture-model", base_url=base_url)
    with pytest.raises(BackendError) as error:
        OpenAICompatibleBackend(config, transport=_Transport()).complete(**_CALL)
    assert not error.value.may_have_billed
    assert "private" not in str(error.value)


def test_local_qwen_callback_protocol_needs_no_transformers_or_network(monkeypatch):
    monkeypatch.setitem(sys.modules, "transformers", None)
    calls = []

    def generate(**request):
        calls.append(request)
        return {"ok": True}

    backend = LocalQwenVLBackend(JudgeConfigSpec(backend="qwen_vl", model="fixture-local"), generate=generate)
    reply = backend.complete(**_CALL)
    assert calls == [_CALL]
    assert not backend.paid
    assert reply.model == "fixture-local"
    assert json.loads(reply.text) == {"ok": True}
    assert reply.usage == {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}


def test_local_qwen_requires_a_disk_model_before_loading_transformers(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "transformers", None)
    cfg = JudgeConfigSpec(backend="qwen_vl", local_model_path=str(tmp_path / "missing-model"))
    backend = LocalQwenVLBackend(cfg)
    with pytest.raises(BackendError, match="local_model_required") as error:
        backend.complete(**_CALL)
    assert not error.value.may_have_billed


def test_mock_accepts_a_sequence_of_structured_fixtures_and_zeroes_usage():
    backend = MockJudge([{"ok": True}, JudgeReply('{"ok":false}', (), {"total_tokens": 100})])
    first = backend.complete(**_CALL)
    second = backend.complete(**_CALL)
    assert not backend.paid
    assert json.loads(first.text) == {"ok": True}
    assert json.loads(second.text) == {"ok": False}
    assert first.usage["total_tokens"] == second.usage["total_tokens"] == 0
    with pytest.raises(BackendError, match="mock_exhausted") as error:
        backend.complete(**_CALL)
    assert not error.value.may_have_billed


def test_mock_can_select_a_fixture_from_the_schema_name():
    backend = MockJudge(lambda **request: {"schema_name": request["schema_name"]})
    assert json.loads(backend.complete(**_CALL).text) == {"schema_name": "score"}
