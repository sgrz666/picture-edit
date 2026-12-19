"""Judge transports for prompts and prepared image bytes."""
from __future__ import annotations

import base64
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from io import BytesIO
import ipaddress
import json
import math
import os
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING, Any, Protocol
from urllib.parse import urlsplit

from ..config import JudgeConfigSpec

if TYPE_CHECKING:
    from requests import Response
    from requests.adapters import BaseAdapter


DEEPSEEK_ORIGIN = "https://api.deepseek.com"
DEEPSEEK_MODEL = "deepseek-flash"
DEEPSEEK_REVISION = "DeepSeek-V4.1-Flash-1017"
_USAGE_FIELDS = (
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "prompt_cache_hit_tokens",
    "prompt_cache_miss_tokens",
)


def _safe_usage(value: Any) -> dict[str, int]:
    if not isinstance(value, dict):
        return {}
    return {
        field: count
        for field in _USAGE_FIELDS
        if type(count := value.get(field)) is int and count >= 0
    }


def _token_fields(value: Any) -> dict | None:
    if not isinstance(value, dict) or not isinstance(value.get("token"), str):
        return None
    probability = value.get("logprob")
    if type(probability) not in (float, int) or not -math.inf < probability <= 0:
        return None
    fields = {"token": value["token"], "logprob": probability}
    octets = value.get("bytes")
    if octets is None and "bytes" in value:
        fields["bytes"] = None
    if isinstance(octets, list) and all(type(byte) is int and 0 <= byte <= 255 for byte in octets):
        fields["bytes"] = list(octets)
    return fields


def _safe_logprobs(value: Any) -> tuple[dict, ...]:
    if not isinstance(value, (list, tuple)):
        return ()
    content = []
    for token in value:
        fields = _token_fields(token)
        if fields is None:
            # Preserve positional integrity for downstream text alignment.
            return ()
        alternatives = token.get("top_logprobs")
        if isinstance(alternatives, list):
            fields["top_logprobs"] = [
                clean for alternative in alternatives if (clean := _token_fields(alternative)) is not None
            ]
        content.append(fields)
    return tuple(content)


@dataclass(frozen=True)
class JudgeReply:
    text: str
    logprobs: Sequence[dict] = field(default_factory=tuple, repr=False)
    usage: dict[str, int] = field(default_factory=dict)
    model: str = ""
    # Exact HTTP status and reply text of a paid transport, kept for run receipts.
    raw: dict | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "logprobs", _safe_logprobs(self.logprobs))
        object.__setattr__(self, "usage", _safe_usage(self.usage))


class BackendError(RuntimeError):
    def __init__(
        self, code: str, *, retryable: bool = False, may_have_billed: bool = True,
        usage: dict | None = None, raw: dict | None = None,
    ):
        super().__init__(code)
        self.code = code
        self.retryable = retryable
        self.may_have_billed = may_have_billed
        self.usage = _safe_usage(usage) if usage is not None else None
        self.raw = raw


class JudgeBackend(Protocol):
    model: str
    revision: str
    paid: bool

    def complete(
        self, *, prompt: str, images: Sequence[tuple[str, bytes]], schema_name: str, schema: dict,
    ) -> JudgeReply: ...


def _api_key(env_var: str, *, default_file: str | None, required: bool) -> str | None:
    key = os.environ.get(env_var, "").strip()
    if not key:
        file_override = os.environ.get(f"{env_var}_FILE", "").strip()
        try:
            if file_override:
                key = Path(file_override).expanduser().read_text(encoding="utf-8").strip()
            elif default_file is not None:
                key = (Path.home() / default_file).read_text(encoding="utf-8").strip()
        except (OSError, UnicodeError, ValueError, RuntimeError):
            key = None
        if file_override and key is None:
            raise BackendError("credential_file_unreadable", may_have_billed=False)
    if key and any(not 33 <= ord(char) <= 126 for char in key):
        raise BackendError("invalid_credential", may_have_billed=False)
    if not key and required:
        raise BackendError("credential_missing", may_have_billed=False)
    return key or None


def _loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _chat_endpoint(base_url: str, *, deepseek: bool) -> tuple[str, bool]:
    valid = False
    try:
        url = urlsplit(base_url)
        port = url.port
        host = url.hostname
        valid = (
            isinstance(base_url, str)
            and bool(host)
            and url.username is None
            and not any(char.isspace() or char in "\\?#" for char in base_url)
            and not url.query
            and not url.fragment
        )
    except (AttributeError, TypeError, ValueError):
        pass
    if not valid:
        raise BackendError("invalid_base_url", may_have_billed=False)
    if deepseek:
        if (url.scheme, host) != ("https", "api.deepseek.com") or port not in (None, 443):
            raise BackendError("invalid_deepseek_origin", may_have_billed=False)
        if url.path.rstrip("/") not in ("", "/v1"):
            raise BackendError("invalid_deepseek_origin", may_have_billed=False)
        return f"{DEEPSEEK_ORIGIN}/chat/completions", True
    local_http = url.scheme == "http" and _loopback(host)
    if url.scheme != "https" and not local_http:
        raise BackendError("invalid_base_url", may_have_billed=False)
    return f"{base_url.rstrip('/')}/chat/completions", not local_http


def _schema_prompt(prompt: str, schema_name: str, schema: dict) -> str:
    json_schema = json.dumps(schema, ensure_ascii=False, separators=(",", ":"))
    return f"{prompt}\n\nReturn one JSON object for {schema_name}, following this JSON Schema:\n{json_schema}"


class _ChatBackend:
    paid = True

    def __init__(self, cfg: JudgeConfigSpec, *, deepseek: bool, transport: BaseAdapter | None):
        self.model = cfg.model
        self.revision = getattr(cfg, "model_revision", None) or (DEEPSEEK_REVISION if deepseek else cfg.model)
        self._endpoint, self._requires_key = _chat_endpoint(cfg.base_url, deepseek=deepseek)
        self._key_env = "DEEPSEEK_API_KEY" if deepseek else "OPENAI_COMPATIBLE_API_KEY"
        self._transport = transport
        read_timeout = cfg.timeout_s
        if type(read_timeout) not in (float, int) or not 0 < read_timeout < math.inf:
            raise BackendError("invalid_timeout", may_have_billed=False)
        connect_timeout = getattr(cfg, "connect_timeout_s", None)
        if connect_timeout is None:
            connect_timeout = min(10.0, read_timeout)
        if type(connect_timeout) not in (float, int) or not 0 < connect_timeout < math.inf:
            raise BackendError("invalid_timeout", may_have_billed=False)
        self._timeout = (connect_timeout, read_timeout)
        self._temperature = cfg.temperature
        self._max_tokens = cfg.max_tokens
        self._use_json_schema = cfg.use_json_schema
        self._logprobs = cfg.logprobs
        self._top_logprobs = cfg.top_logprobs
        self._reasoning_effort = cfg.reasoning_effort if deepseek else None

    def _post(self, payload: dict) -> Response:
        try:
            import requests
        except ImportError:
            requests = None
        if requests is None:
            raise BackendError("requests_unavailable", may_have_billed=False)
        default_file = ".secrets/deepseek_api_key" if self._key_env == "DEEPSEEK_API_KEY" else None
        key = _api_key(self._key_env, default_file=default_file, required=self._requires_key)
        headers = {"Authorization": f"Bearer {key}"} if key is not None else {}
        try:
            with requests.Session() as session:
                session.trust_env = False
                if self._transport is not None:
                    session.mount("https://", self._transport)
                    session.mount("http://", self._transport)
                return session.post(
                    self._endpoint,
                    json=payload,
                    headers=headers,
                    timeout=self._timeout,
                    allow_redirects=False,
                )
        except requests.exceptions.ConnectTimeout:
            error = BackendError("connect_timeout", retryable=True, may_have_billed=False)
        except requests.exceptions.ReadTimeout:
            error = BackendError("read_timeout", retryable=True)
        except (requests.exceptions.Timeout, requests.exceptions.ConnectionError):
            # ConnectionError can also mean the peer disconnected after accepting input.
            error = BackendError("connection_error", retryable=True)
        except (requests.exceptions.RequestException, TypeError, ValueError):
            error = BackendError("transport_error")
        raise error

    def complete(
        self, *, prompt: str, images: Sequence[tuple[str, bytes]], schema_name: str, schema: dict,
    ) -> JudgeReply:
        response_format = {"type": "json_object"}
        if self._use_json_schema:
            response_format = {
                "type": "json_schema",
                "json_schema": {"name": schema_name, "strict": True, "schema": schema},
            }
        else:
            prompt = _schema_prompt(prompt, schema_name, schema)
        blocks = [{"type": "text", "text": prompt}]
        for label, png in images:
            blocks.append({"type": "text", "text": label})
            data = base64.b64encode(png).decode("ascii")
            blocks.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{data}"}})
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": blocks}],
            "response_format": response_format,
            "temperature": self._temperature,
            "max_tokens": self._max_tokens,
            "logprobs": self._logprobs,
        }
        if self._logprobs:
            payload["top_logprobs"] = self._top_logprobs
        if self._reasoning_effort is not None:
            payload["reasoning_effort"] = self._reasoning_effort
        response = self._post(payload)
        return _chat_reply(response, model=self.model)


def _chat_reply(response: Response, *, model: str) -> JudgeReply:
    status = response.status_code
    try:
        body = response.json()
    except ValueError:
        body = None
    raw = {"status_code": status, "text": response.text}
    body = body if isinstance(body, dict) else {}
    usage = _safe_usage(body.get("usage"))
    if not 200 <= status < 300:
        raise BackendError(
            f"http_{status}",
            retryable=status in (408, 409, 425, 429) or status >= 500,
            may_have_billed=bool(usage) or status == 408 or status >= 500,
            usage=usage or None, raw=raw,
        )
    choices = body.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise BackendError("invalid_response", retryable=True, usage=usage or None, raw=raw)
    choice = choices[0]
    finish_reason = choice.get("finish_reason")
    if finish_reason == "length":
        raise BackendError("response_truncated", usage=usage or None, raw=raw)
    if finish_reason in ("insufficient_system_resource", "aborted"):
        raise BackendError("response_interrupted", retryable=True, usage=usage or None, raw=raw)
    message = choice.get("message")
    if not isinstance(message, dict):
        raise BackendError("invalid_response", retryable=True, usage=usage or None, raw=raw)
    if finish_reason == "content_filter" or message.get("refusal"):
        raise BackendError("response_refused", usage=usage or None, raw=raw)
    text = message.get("content")
    if not isinstance(text, str) or not text.strip():
        raise BackendError("empty_response", retryable=True, usage=usage or None, raw=raw)
    logprobs = choice.get("logprobs")
    response_model = body.get("model")
    return JudgeReply(
        text=text,
        logprobs=logprobs.get("content") if isinstance(logprobs, dict) else (),
        usage=usage,
        model=response_model if isinstance(response_model, str) and response_model else model,
        raw=raw,
    )


class DeepSeekBackend(_ChatBackend):
    def __init__(self, cfg: JudgeConfigSpec, *, transport: BaseAdapter | None = None):
        if cfg.model != DEEPSEEK_MODEL:
            raise BackendError("invalid_deepseek_model", may_have_billed=False)
        if type(cfg.max_tokens) is not int or cfg.max_tokens < 3072:
            raise BackendError("invalid_deepseek_max_tokens", may_have_billed=False)
        super().__init__(cfg, deepseek=True, transport=transport)


class OpenAICompatibleBackend(_ChatBackend):
    def __init__(self, cfg: JudgeConfigSpec, *, transport: BaseAdapter | None = None):
        super().__init__(cfg, deepseek=False, transport=transport)


class _FixtureCallable(Protocol):
    def __call__(
        self, *, prompt: str, images: Sequence[tuple[str, bytes]], schema_name: str, schema: dict,
    ) -> JudgeReply | str | dict: ...


def _offline_reply(result: JudgeReply | str | dict, *, model: str) -> JudgeReply:
    logprobs = ()
    if isinstance(result, JudgeReply):
        logprobs = result.logprobs
        result = result.text
    if isinstance(result, dict):
        result = json.dumps(result, ensure_ascii=False, separators=(",", ":"))
    if not isinstance(result, str):
        raise BackendError("invalid_local_response", may_have_billed=False)
    return JudgeReply(
        text=result, logprobs=logprobs,
        usage={"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}, model=model,
    )


def _load_qwen_generator(model_path: str | None, *, max_tokens: int) -> _FixtureCallable:
    if model_path is None or not Path(model_path).is_dir():
        raise BackendError("local_model_required", may_have_billed=False)
    try:
        import torch
        from PIL import Image
        from transformers import AutoModelForImageTextToText, AutoProcessor

        device = "cuda" if torch.cuda.is_available() else "cpu"
        processor = AutoProcessor.from_pretrained(model_path, local_files_only=True, trust_remote_code=False)
        model = AutoModelForImageTextToText.from_pretrained(
            model_path, dtype="auto", device_map={"": device},
            use_safetensors=True, local_files_only=True, trust_remote_code=False,
        ).eval().requires_grad_(False)
    except Exception:
        processor = None
    if processor is None:
        raise BackendError("local_model_load_failed", may_have_billed=False)

    def generate(*, prompt, images, schema_name, schema):
        blocks = [{"type": "text", "text": _schema_prompt(prompt, schema_name, schema)}]
        decoded = []
        for label, png in images:
            with Image.open(BytesIO(png)) as image:
                rgb = image.convert("RGB")
            decoded.append(rgb)
            blocks.extend(({"type": "text", "text": label}, {"type": "image", "image": rgb}))
        message = [{"role": "user", "content": blocks}]
        text = processor.apply_chat_template(message, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[text], images=decoded or None, return_tensors="pt").to(device)
        with torch.inference_mode():
            generated = model.generate(**inputs, do_sample=False, max_new_tokens=max_tokens)
        return processor.batch_decode(generated[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0]

    return generate


class LocalQwenVLBackend:
    paid = False

    def __init__(self, cfg: JudgeConfigSpec, *, generate: _FixtureCallable | None = None):
        self._model_path = cfg.local_model_path
        self.model = cfg.model if cfg.model not in (DEEPSEEK_MODEL, "gemini-4-hydrogen-high", "gemini-helium-high") else (
            Path(self._model_path).name if self._model_path else "qwen-vl"
        )
        self.revision = getattr(cfg, "model_revision", None) or "local"
        self._max_tokens = cfg.max_tokens
        self._generate = generate
        self._lock = Lock()

    def complete(
        self, *, prompt: str, images: Sequence[tuple[str, bytes]], schema_name: str, schema: dict,
    ) -> JudgeReply:
        with self._lock:
            if self._generate is None:
                self._generate = _load_qwen_generator(self._model_path, max_tokens=self._max_tokens)
            try:
                result = self._generate(prompt=prompt, images=images, schema_name=schema_name, schema=schema)
            except Exception:
                result = None
        if result is None:
            raise BackendError("local_inference_failed", may_have_billed=False)
        return _offline_reply(result, model=self.model)


class MockJudge:
    paid = False

    def __init__(
        self, responses: JudgeReply | str | dict | Sequence[JudgeReply | str | dict] | _FixtureCallable | None = None,
        *, model: str = "mock", revision: str = "mock-v1",
    ):
        self.model = model
        self.revision = revision
        self._responses = {} if responses is None else responses
        self._queue = None
        self._lock = Lock()
        if isinstance(responses, Sequence) and not isinstance(responses, str):
            self._queue = deque(responses)

    def complete(
        self, *, prompt: str, images: Sequence[tuple[str, bytes]], schema_name: str, schema: dict,
    ) -> JudgeReply:
        if self._queue is not None:
            with self._lock:
                if not self._queue:
                    raise BackendError("mock_exhausted", may_have_billed=False)
                response = self._queue.popleft()
        elif callable(self._responses):
            response = self._responses(prompt=prompt, images=images, schema_name=schema_name, schema=schema)
        else:
            response = self._responses
        return _offline_reply(response, model=self.model)


def make_backend(cfg: JudgeConfigSpec) -> JudgeBackend:
    if cfg.backend == "gemini_cli":
        from .gemini_cli import HydrogenHigh
        return HydrogenHigh(cfg)
    if cfg.backend == "deepseek":
        return DeepSeekBackend(cfg)
    if cfg.backend == "openai_compatible":
        return OpenAICompatibleBackend(cfg)
    if cfg.backend == "qwen_vl":
        return LocalQwenVLBackend(cfg)
    if cfg.backend == "mock":
        model = "mock" if cfg.model in (DEEPSEEK_MODEL, "gemini-4-hydrogen-high", "gemini-helium-high") else cfg.model
        return MockJudge(model=model, revision=getattr(cfg, "model_revision", None) or "mock-v1")
    raise BackendError("unsupported_backend", may_have_billed=False)
