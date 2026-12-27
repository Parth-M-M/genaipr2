"""Unified multi-provider LLM & image client for GenAI PR 2.

Supports:
- Gemini (OpenAI-compatible endpoint AND native google-genai helper)
- Groq (OpenAI-compatible endpoint)
- OpenAI (optional, prepaid)
- Cloudflare Workers AI (FLUX.1 schnell image generation)

All calls are logged to calls_log.csv with token usage, latency, cost estimate, and retry metadata.
"""

from __future__ import annotations

import base64
import csv
import json
import os
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Generator, TypeVar

import requests
from dotenv import load_dotenv
from openai import APIStatusError, AuthenticationError, OpenAI, RateLimitError as OpenAIRateLimitError
from pydantic import BaseModel, ValidationError

load_dotenv()

T = TypeVar("T", bound=BaseModel)

ROOT_DIR = Path(__file__).resolve().parent
CALLS_LOG_PATH = ROOT_DIR / "calls_log.csv"
LOG_HEADERS = [
    "timestamp",
    "provider",
    "model",
    "tool",
    "input_tokens",
    "output_tokens",
    "total_tokens",
    "latency_sec",
    "ttft_sec",
    "estimated_cost_usd",
    "success",
    "retries",
    "error_type",
    "notes",
]

# Checked: 2026-12-27. Verify current pricing in provider docs before final submission.
MODEL_PRICING_USD_PER_1M: dict[str, tuple[float, float]] = {
    # (input_per_1m, output_per_1m) — Paid-tier list prices (free tier is $0 within quotas)
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gemini-3.1-flash-lite": (0.25, 1.50),
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "openai/gpt-oss-120b": (0.33, 0.71),
    "openai/gpt-oss-20b": (0.17, 0.36),
    "qwen/qwen3.8-27b": (0.80, 4.00),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-5-mini": (0.25, 2.00),
}


@dataclass(frozen=True)
class ProviderSpec:
    name: str
    display_name: str
    api_key_env: str
    base_url_env: str
    default_base_url: str
    model_env: str
    default_model: str
    vision_model_env: str
    default_vision_model: str
    free_tier_available: bool
    max_images_per_request: int = 5


PROVIDERS: dict[str, ProviderSpec] = {
    "gemini": ProviderSpec(
        name="gemini",
        display_name="Gemini (Free Tier)",
        api_key_env="GEMINI_API_KEY",
        base_url_env="GEMINI_BASE_URL",
        default_base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        model_env="GEMINI_MODEL",
        default_model="gemini-3.5-flash-lite",
        vision_model_env="GEMINI_VISION_MODEL",
        default_vision_model="gemini-3.5-flash-lite",
        free_tier_available=True,
        max_images_per_request=10,
    ),
    "groq": ProviderSpec(
        name="groq",
        display_name="Groq (Free Tier)",
        api_key_env="GROQ_API_KEY",
        base_url_env="GROQ_BASE_URL",
        default_base_url="https://api.groq.com/openai/v1",
        model_env="GROQ_MODEL",
        default_model="openai/gpt-oss-20b",
        vision_model_env="GROQ_VISION_MODEL",
        default_vision_model="qwen/qwen3.8-27b",
        free_tier_available=True,
        max_images_per_request=3,
    ),
    "openai": ProviderSpec(
        name="openai",
        display_name="OpenAI (Optional / Paid)",
        api_key_env="OPENAI_API_KEY",
        base_url_env="OPENAI_BASE_URL",
        default_base_url="https://api.openai.com/v1",
        model_env="OPENAI_MODEL",
        default_model="gpt-4o-mini",
        vision_model_env="OPENAI_VISION_MODEL",
        default_vision_model="gpt-4o-mini",
        free_tier_available=False,
        max_images_per_request=10,
    ),
}


# ---------------------------------------------------------------------------
# Custom exceptions with user-friendly messages
# ---------------------------------------------------------------------------
class LLMClientError(Exception):
    """Base error for multi-provider client failures."""


class ProviderConfigError(LLMClientError):
    """Raised when an API key or required account variable is missing."""


class AuthError(LLMClientError):
    """Raised when the provider rejects the API key (401/403)."""


class RateLimitError(LLMClientError):
    """Raised when free-tier or account rate limits are hit (429)."""


class StructuredOutputError(LLMClientError):
    """Raised when structured Pydantic validation fails after all retries."""


# ---------------------------------------------------------------------------
# Configuration, pricing, and logging helpers
# ---------------------------------------------------------------------------
def is_placeholder(value: str | None) -> bool:
    if not value:
        return True
    v = value.strip().lower()
    return not v or v.startswith("your_") or v.endswith("_here")


def get_provider_spec(provider: str) -> ProviderSpec:
    key = provider.strip().lower()
    if key not in PROVIDERS:
        raise ProviderConfigError(f"Unknown provider '{provider}'. Choose from: {', '.join(PROVIDERS)}")
    return PROVIDERS[key]


def redact_secret(text: str, secret: str | None) -> str:
    """Scrub a secret value out of error messages or logs before display/storage."""
    cleaned = str(text)
    if secret and len(secret.strip()) >= 6:
        cleaned = cleaned.replace(secret.strip(), "[REDACTED]")
    return cleaned


def get_api_key(provider: str, api_key_override: str | None = None) -> str:
    spec = get_provider_spec(provider)
    if api_key_override and not is_placeholder(api_key_override):
        return api_key_override.strip()
    raw = os.getenv(spec.api_key_env, "").strip()
    if is_placeholder(raw):
        raise ProviderConfigError(
            f"{spec.display_name} API key missing. Set {spec.api_key_env} in .env or enter a temporary key in the sidebar."
        )
    return raw


def get_default_model(provider: str, vision: bool = False) -> str:
    spec = get_provider_spec(provider)
    if vision:
        return os.getenv(spec.vision_model_env, "").strip() or spec.default_vision_model
    return os.getenv(spec.model_env, "").strip() or spec.default_model


def is_provider_configured(provider: str, api_key_override: str | None = None) -> bool:
    try:
        get_api_key(provider, api_key_override=api_key_override)
        return True
    except ProviderConfigError:
        return False


def is_cloudflare_configured(
    cf_token_override: str | None = None,
    cf_account_id_override: str | None = None,
) -> bool:
    token = (cf_token_override or "").strip() or os.getenv("CLOUDFLARE_API_TOKEN", "").strip()
    account_id = (cf_account_id_override or "").strip() or os.getenv("CLOUDFLARE_ACCOUNT_ID", "").strip()
    return not is_placeholder(token) and not is_placeholder(account_id)


def estimate_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    """Estimate equivalent paid-tier API cost in USD (free-tier requests are billed $0 within quota)."""
    in_price, out_price = MODEL_PRICING_USD_PER_1M.get(model, (0.0, 0.0))
    cost = (input_tokens / 1_000_000.0) * in_price + (output_tokens / 1_000_000.0) * out_price
    return round(cost, 6)


def ensure_log_file(log_path: Path = CALLS_LOG_PATH) -> None:
    if not log_path.exists() or log_path.stat().st_size == 0:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(LOG_HEADERS)


def log_call(
    *,
    provider: str,
    model: str,
    tool: str,
    input_tokens: int = 0,
    output_tokens: int = 0,
    latency_sec: float = 0.0,
    ttft_sec: float | None = None,
    success: bool = True,
    retries: int = 0,
    error_type: str = "",
    notes: str = "",
    log_path: Path = CALLS_LOG_PATH,
) -> None:
    ensure_log_file(log_path)
    total_tokens = int(input_tokens or 0) + int(output_tokens or 0)
    cost = estimate_cost_usd(model, int(input_tokens or 0), int(output_tokens or 0))
    row = [
        datetime.now(timezone.utc).isoformat(timespec="seconds"),
        provider,
        model,
        tool,
        int(input_tokens or 0),
        int(output_tokens or 0),
        total_tokens,
        round(float(latency_sec), 3),
        "" if ttft_sec is None else round(float(ttft_sec), 3),
        cost,
        bool(success),
        int(retries),
        error_type,
        notes.replace("\n", " ")[:220],
    ]
    with log_path.open("a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(row)


def _translate_exception(provider: str, exc: Exception) -> LLMClientError:
    if isinstance(exc, LLMClientError):
        return exc
    if isinstance(exc, OpenAIRateLimitError):
        return RateLimitError(
            f"Rate limit hit on {provider} (HTTP 429). Wait a minute or switch provider in the sidebar. Details: {exc}"
        )
    if isinstance(exc, AuthenticationError):
        return AuthError(
            f"Authentication failed for {provider}. Check your API key in .env (never paste it into code). Details: {exc}"
        )
    if isinstance(exc, APIStatusError):
        code = getattr(exc, "status_code", None)
        if code == 429:
            return RateLimitError(f"Rate limit hit on {provider} (HTTP 429). Details: {exc}")
        if code in (401, 403):
            return AuthError(f"Invalid or unauthorized key for {provider} (HTTP {code}). Details: {exc}")
        return LLMClientError(f"{provider} API error (HTTP {code}): {exc}")
    return LLMClientError(f"{provider} call failed: {exc}")


def _build_openai_client(provider: str, api_key_override: str | None = None) -> tuple[OpenAI, ProviderSpec]:
    spec = get_provider_spec(provider)
    api_key = get_api_key(provider, api_key_override=api_key_override)
    base_url = os.getenv(spec.base_url_env, "").strip() or spec.default_base_url
    client = OpenAI(api_key=api_key, base_url=base_url)
    return client, spec


def _estimate_tokens_fallback(text: str) -> int:
    if not text:
        return 0
    try:
        import tiktoken

        enc = tiktoken.get_encoding("cl100k_base")
        return len(enc.encode(text))
    except Exception:
        return max(1, len(text) // 4)


# ---------------------------------------------------------------------------
# Chat completions (non-streaming & streaming)
# ---------------------------------------------------------------------------
@dataclass
class ChatResult:
    content: str
    provider: str
    model: str
    input_tokens: int
    output_tokens: int
    total_tokens: int
    latency_sec: float
    estimated_cost_usd: float
    raw_usage_available: bool = True
    ttft_sec: float | None = None
    extra: dict[str, Any] = field(default_factory=dict)


def chat(
    provider: str,
    messages: list[dict[str, Any]],
    stream: bool = False,
    model: str | None = None,
    tool: str = "general",
    temperature: float = 0.3,
    log_enabled: bool = True,
    api_key_override: str | None = None,
    **params: Any,
) -> ChatResult | Generator[str, None, ChatResult]:
    """Unified chat completion wrapper for Gemini, Groq, and OpenAI.

    When stream=False, returns ChatResult.
    When stream=True, returns a generator yielding text deltas and returning ChatResult.
    """
    spec = get_provider_spec(provider)
    chosen_model = model or get_default_model(provider)

    if stream:
        return _stream_chat_gen(
            provider=spec.name,
            messages=messages,
            model=chosen_model,
            tool=tool,
            temperature=temperature,
            log_enabled=log_enabled,
            api_key_override=api_key_override,
            **params,
        )

    client, _ = _build_openai_client(spec.name, api_key_override=api_key_override)
    start = time.perf_counter()
    try:
        response = client.chat.completions.create(
            model=chosen_model,
            messages=messages,
            temperature=temperature,
            **params,
        )
        latency = time.perf_counter() - start
        content = response.choices[0].message.content or ""
        usage = getattr(response, "usage", None)
        if usage and getattr(usage, "prompt_tokens", None) is not None:
            in_tok = int(usage.prompt_tokens or 0)
            out_tok = int(usage.completion_tokens or 0)
            raw_avail = True
        else:
            in_tok = _estimate_tokens_fallback(json.dumps(messages, ensure_ascii=False))
            out_tok = _estimate_tokens_fallback(content)
            raw_avail = False

        cost = estimate_cost_usd(chosen_model, in_tok, out_tok)
        if log_enabled:
            log_call(
                provider=spec.name,
                model=chosen_model,
                tool=tool,
                input_tokens=in_tok,
                output_tokens=out_tok,
                latency_sec=latency,
                success=True,
                retries=0,
            )
        return ChatResult(
            content=content,
            provider=spec.name,
            model=chosen_model,
            input_tokens=in_tok,
            output_tokens=out_tok,
            total_tokens=in_tok + out_tok,
            latency_sec=latency,
            estimated_cost_usd=cost,
            raw_usage_available=raw_avail,
        )
    except Exception as exc:
        latency = time.perf_counter() - start
        mapped = _translate_exception(spec.name, exc)
        safe_msg = redact_secret(str(mapped), api_key_override)
        if safe_msg != str(mapped):
            mapped = type(mapped)(safe_msg)
        if log_enabled:
            log_call(
                provider=spec.name,
                model=chosen_model,
                tool=tool,
                latency_sec=latency,
                success=False,
                retries=0,
                error_type=type(mapped).__name__,
                notes=safe_msg,
            )
        raise mapped from exc


def _stream_chat_gen(
    *,
    provider: str,
    messages: list[dict[str, Any]],
    model: str,
    tool: str,
    temperature: float,
    log_enabled: bool,
    stats_out: dict[str, Any] | None = None,
    api_key_override: str | None = None,
    **params: Any,
) -> Generator[str, None, ChatResult]:
    client, _ = _build_openai_client(provider, api_key_override=api_key_override)
    start = time.perf_counter()
    ttft: float | None = None
    chunks: list[str] = []
    in_tok = 0
    out_tok = 0
    raw_avail = False

    try:
        create_kwargs: dict[str, Any] = dict(
            model=model,
            messages=messages,
            temperature=temperature,
            stream=True,
            **params,
        )
        stream_resp = client.chat.completions.create(**create_kwargs)
        for chunk in stream_resp:
            if getattr(chunk, "usage", None):
                u = chunk.usage
                if getattr(u, "prompt_tokens", None) is not None:
                    in_tok = int(u.prompt_tokens or 0)
                    out_tok = int(u.completion_tokens or 0)
                    raw_avail = True
            choices = getattr(chunk, "choices", None) or []
            if choices:
                delta = getattr(choices[0], "delta", None)
                text = getattr(delta, "content", None) if delta else None
                if text:
                    if ttft is None:
                        ttft = time.perf_counter() - start
                    chunks.append(text)
                    yield text

        latency = time.perf_counter() - start
        full_text = "".join(chunks)
        if not raw_avail:
            in_tok = _estimate_tokens_fallback(json.dumps(messages, ensure_ascii=False))
            out_tok = _estimate_tokens_fallback(full_text)
        cost = estimate_cost_usd(model, in_tok, out_tok)

        result = ChatResult(
            content=full_text,
            provider=provider,
            model=model,
            input_tokens=in_tok,
            output_tokens=out_tok,
            total_tokens=in_tok + out_tok,
            latency_sec=latency,
            ttft_sec=ttft,
            estimated_cost_usd=cost,
            raw_usage_available=raw_avail,
        )
        if stats_out is not None:
            stats_out.update(
                input_tokens=in_tok,
                output_tokens=out_tok,
                total_tokens=in_tok + out_tok,
                latency_sec=latency,
                ttft_sec=ttft,
                estimated_cost_usd=cost,
                model=model,
                provider=provider,
            )
        if log_enabled:
            log_call(
                provider=provider,
                model=model,
                tool=tool,
                input_tokens=in_tok,
                output_tokens=out_tok,
                latency_sec=latency,
                ttft_sec=ttft,
                success=True,
                retries=0,
            )
        return result
    except Exception as exc:
        latency = time.perf_counter() - start
        mapped = _translate_exception(provider, exc)
        safe_msg = redact_secret(str(mapped), api_key_override)
        if safe_msg != str(mapped):
            mapped = type(mapped)(safe_msg)
        if log_enabled:
            log_call(
                provider=provider,
                model=model,
                tool=tool,
                latency_sec=latency,
                ttft_sec=ttft,
                success=False,
                retries=0,
                error_type=type(mapped).__name__,
                notes=safe_msg,
            )
        raise mapped from exc


def stream_chat_with_stats(
    provider: str,
    messages: list[dict[str, Any]],
    model: str | None = None,
    tool: str = "streaming",
    temperature: float = 0.4,
    api_key_override: str | None = None,
    **params: Any,
) -> tuple[Generator[str, None, ChatResult], dict[str, Any]]:
    """Convenience helper for Streamlit `st.write_stream` that populates `stats` when exhausted."""
    chosen_model = model or get_default_model(provider)
    stats: dict[str, Any] = {}
    gen = _stream_chat_gen(
        provider=get_provider_spec(provider).name,
        messages=messages,
        model=chosen_model,
        tool=tool,
        temperature=temperature,
        log_enabled=True,
        stats_out=stats,
        api_key_override=api_key_override,
        **params,
    )
    return gen, stats


# ---------------------------------------------------------------------------
# Native Gemini helper (for Task 4 comparison with response_mime_type + response_schema)
# ---------------------------------------------------------------------------
def chat_gemini_native_json(
    prompt: str,
    model_cls: type[T] | None = None,
    model: str | None = None,
    temperature: float = 0.2,
) -> ChatResult:
    """Call Google's native google-genai SDK with response_mime_type='application/json'."""
    from google import genai
    from google.genai import types

    api_key = get_api_key("gemini")
    chosen_model = model or get_default_model("gemini")
    client = genai.Client(api_key=api_key)

    config_kwargs: dict[str, Any] = {
        "response_mime_type": "application/json",
        "temperature": temperature,
    }
    if model_cls is not None:
        config_kwargs["response_schema"] = model_cls

    start = time.perf_counter()
    try:
        resp = client.models.generate_content(
            model=chosen_model,
            contents=prompt,
            config=types.GenerateContentConfig(**config_kwargs),
        )
        latency = time.perf_counter() - start
        usage = getattr(resp, "usage_metadata", None)
        in_tok = int(getattr(usage, "prompt_token_count", 0) or 0)
        out_tok = int(getattr(usage, "candidates_token_count", 0) or 0)
        content = getattr(resp, "text", "") or ""
        return ChatResult(
            content=content,
            provider="gemini_native",
            model=chosen_model,
            input_tokens=in_tok,
            output_tokens=out_tok,
            total_tokens=in_tok + out_tok,
            latency_sec=latency,
            estimated_cost_usd=estimate_cost_usd(chosen_model, in_tok, out_tok),
            raw_usage_available=usage is not None,
        )
    except Exception as exc:
        raise _translate_exception("gemini", exc) from exc


# ---------------------------------------------------------------------------
# JSON stripping & structured output with self-correcting Pydantic retry loop
# ---------------------------------------------------------------------------
_CODE_FENCE_RE = re.compile(r"```(?:json|JSON)?\s*(.*?)\s*```", re.DOTALL)


def extract_json_text(raw: str) -> str:
    """Strip Markdown code fences and isolate the outermost JSON object/array if wrapped in prose."""
    text = (raw or "").strip()
    if not text:
        return text

    fence_match = _CODE_FENCE_RE.search(text)
    if fence_match:
        text = fence_match.group(1).strip()

    # If the text already starts cleanly with { or [, return it
    if (text.startswith("{") and text.endswith("}")) or (text.startswith("[") and text.endswith("]")):
        return text

    # Otherwise extract the widest {...} or [...] slice
    first_obj, last_obj = text.find("{"), text.rfind("}")
    first_arr, last_arr = text.find("["), text.rfind("]")

    candidates: list[tuple[int, str]] = []
    if first_obj != -1 and last_obj > first_obj:
        candidates.append((first_obj, text[first_obj : last_obj + 1]))
    if first_arr != -1 and last_arr > first_arr:
        candidates.append((first_arr, text[first_arr : last_arr + 1]))
    if candidates:
        candidates.sort(key=lambda pair: pair[0])
        return candidates[0][1].strip()
    return text


def get_structured(
    model_cls: type[T],
    messages: list[dict[str, Any]],
    provider: str = "gemini",
    model: str | None = None,
    max_retries: int = 3,
    tool: str = "structured",
    temperature: float = 0.2,
    use_json_mode: bool = True,
    mock_outputs: list[str] | None = None,
    log_enabled: bool = True,
    api_key_override: str | None = None,
) -> tuple[T, dict[str, Any]]:
    """Request structured JSON matching `model_cls`, feeding validation errors back to retry.

    Returns: (validated_pydantic_instance, meta_dict)
    `meta_dict` includes attempts, retries, input_tokens, output_tokens, total_tokens,
    latency_sec, estimated_cost_usd, attempt_history, provider, model.
    """
    spec_name = "mock" if mock_outputs is not None else get_provider_spec(provider).name
    chosen_model = "mock-model" if mock_outputs is not None else (model or get_default_model(spec_name))

    schema_str = json.dumps(model_cls.model_json_schema(), indent=2)
    system_instruction = (
        "You must respond ONLY with a valid JSON object matching this exact JSON Schema. "
        "Do not include explanations or Markdown fences.\n\n"
        f"JSON Schema:\n{schema_str}"
    )

    working_messages: list[dict[str, Any]] = [{"role": "system", "content": system_instruction}]
    for m in messages:
        working_messages.append(dict(m))

    total_in = 0
    total_out = 0
    total_latency = 0.0
    history: list[dict[str, Any]] = []

    for attempt in range(1, max_retries + 1):
        raw_text = ""
        if mock_outputs is not None:
            idx = min(attempt - 1, len(mock_outputs) - 1)
            raw_text = mock_outputs[idx]
            total_in += _estimate_tokens_fallback(json.dumps(working_messages, ensure_ascii=False))
            total_out += _estimate_tokens_fallback(raw_text)
        else:
            params: dict[str, Any] = {}
            if use_json_mode:
                params["response_format"] = {"type": "json_object"}
            res = chat(
                provider=spec_name,
                messages=working_messages,
                stream=False,
                model=chosen_model,
                tool=tool,
                temperature=temperature,
                log_enabled=False,
                api_key_override=api_key_override,
                **params,
            )
            assert isinstance(res, ChatResult)
            raw_text = res.content
            total_in += res.input_tokens
            total_out += res.output_tokens
            total_latency += res.latency_sec

        cleaned = extract_json_text(raw_text)
        try:
            parsed_obj = json.loads(cleaned)
            validated = model_cls.model_validate(parsed_obj)
            history.append({"attempt": attempt, "status": "valid", "error": "", "raw_preview": raw_text[:200]})
            cost = estimate_cost_usd(chosen_model, total_in, total_out)
            if log_enabled:
                log_call(
                    provider=spec_name,
                    model=chosen_model,
                    tool=tool,
                    input_tokens=total_in,
                    output_tokens=total_out,
                    latency_sec=total_latency,
                    success=True,
                    retries=attempt - 1,
                )
            return validated, {
                "provider": spec_name,
                "model": chosen_model,
                "attempts": attempt,
                "retries": attempt - 1,
                "input_tokens": total_in,
                "output_tokens": total_out,
                "total_tokens": total_in + total_out,
                "latency_sec": round(total_latency, 3),
                "estimated_cost_usd": cost,
                "attempt_history": history,
            }
        except (json.JSONDecodeError, ValidationError) as err:
            err_msg = str(err)
            history.append(
                {"attempt": attempt, "status": "failed", "error": err_msg[:500], "raw_preview": raw_text[:200]}
            )
            working_messages.append({"role": "assistant", "content": raw_text})
            working_messages.append(
                {
                    "role": "user",
                    "content": (
                        "Your previous JSON output failed validation with this exact error:\n"
                        f"{err_msg}\n\n"
                        "Fix every issue and return ONLY a corrected valid JSON object matching the schema."
                    ),
                }
            )

    if log_enabled:
        log_call(
            provider=spec_name,
            model=chosen_model,
            tool=tool,
            input_tokens=total_in,
            output_tokens=total_out,
            latency_sec=total_latency,
            success=False,
            retries=max_retries - 1,
            error_type="StructuredOutputError",
            notes=history[-1]["error"] if history else "Validation failed",
        )
    raise StructuredOutputError(
        f"Failed to produce valid {model_cls.__name__} JSON after {max_retries} attempts. "
        f"Last error: {history[-1]['error'] if history else 'unknown'}"
    )


# ---------------------------------------------------------------------------
# Multimodal vision message helpers
# ---------------------------------------------------------------------------
def encode_image_to_data_url(image_bytes: bytes, mime_type: str = "image/png") -> str:
    b64 = base64.b64encode(image_bytes).decode("ascii")
    return f"data:{mime_type};base64,{b64}"


def build_vision_messages(
    prompt: str,
    images: list[tuple[bytes, str]],
    provider: str = "gemini",
) -> list[dict[str, Any]]:
    """Build OpenAI-style multimodal messages with image_url data URIs."""
    spec = get_provider_spec(provider)
    if len(images) > spec.max_images_per_request:
        raise LLMClientError(
            f"{spec.display_name} accepts at most {spec.max_images_per_request} images per request (got {len(images)})."
        )
    content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
    for img_bytes, mime_type in images:
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": encode_image_to_data_url(img_bytes, mime_type=mime_type)},
            }
        )
    return [{"role": "user", "content": content}]


# ---------------------------------------------------------------------------
# Cloudflare Workers AI — FLUX.1 schnell image generation (Task 8)
# ---------------------------------------------------------------------------
def generate_image_cloudflare(
    prompt: str,
    steps: int = 4,
    timeout: int = 60,
    log_enabled: bool = True,
    cf_token_override: str | None = None,
    cf_account_id_override: str | None = None,
) -> tuple[bytes, dict[str, Any]]:
    """Generate an image with Cloudflare Workers AI FLUX.1 schnell (free daily allocation).

    Docs endpoint:
      POST https://api.cloudflare.com/client/v4/accounts/{ACCOUNT_ID}/ai/run/@cf/black-forest-labs/flux-1-schnell
    Returns JSON envelope with `result.image` as base64-encoded image bytes.
    """
    token = (cf_token_override or "").strip() or os.getenv("CLOUDFLARE_API_TOKEN", "").strip()
    account_id = (cf_account_id_override or "").strip() or os.getenv("CLOUDFLARE_ACCOUNT_ID", "").strip()
    model = os.getenv("CLOUDFLARE_IMAGE_MODEL", "").strip() or "@cf/black-forest-labs/flux-1-schnell"

    if is_placeholder(token) or is_placeholder(account_id):
        raise ProviderConfigError(
            "Cloudflare Workers AI credentials missing. Set them in .env or enter temporary credentials in the sidebar."
        )

    url = f"https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/{model}"
    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
    }
    payload = {"prompt": prompt, "steps": max(1, min(8, int(steps)))}

    start = time.perf_counter()
    try:
        resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
        latency = time.perf_counter() - start
        if resp.status_code == 429:
            raise RateLimitError("Cloudflare Workers AI rate limit hit (HTTP 429).")
        if resp.status_code in (401, 403):
            raise AuthError(f"Cloudflare authentication failed (HTTP {resp.status_code}). Check token permissions.")
        resp.raise_for_status()

        data = resp.json()
        if not data.get("success", False):
            raise LLMClientError(f"Cloudflare API reported failure: {data.get('errors')}")
        img_b64 = (data.get("result") or {}).get("image")
        if not img_b64:
            raise LLMClientError("Cloudflare response did not contain result.image base64 data.")

        img_bytes = base64.b64decode(img_b64)
        if log_enabled:
            log_call(
                provider="cloudflare",
                model=model,
                tool="image_gen",
                latency_sec=latency,
                success=True,
                retries=0,
                notes=f"steps={steps}, bytes={len(img_bytes)}",
            )
        return img_bytes, {"provider": "cloudflare", "model": model, "latency_sec": round(latency, 3)}
    except Exception as exc:
        latency = time.perf_counter() - start
        mapped = _translate_exception("cloudflare", exc)
        safe_msg = redact_secret(redact_secret(str(mapped), cf_token_override), cf_account_id_override)
        if safe_msg != str(mapped):
            mapped = type(mapped)(safe_msg)
        if log_enabled:
            log_call(
                provider="cloudflare",
                model=model,
                tool="image_gen",
                latency_sec=latency,
                success=False,
                retries=0,
                error_type=type(mapped).__name__,
                notes=safe_msg,
            )
        raise mapped from exc
