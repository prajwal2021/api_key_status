#!/usr/bin/env python3
"""
Probe unknown API keys: send a minimal chat message, wait for a reply,
then show redacted request/response and which vendor/model worked.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable, Optional
from urllib.parse import quote

import httpx

TIMEOUT = 60.0
USER_PROMPT = "Say hello in one short reply (one line)."

# Truncate huge JSON/text for terminal output
MAX_BODY_CHARS = 12000


@dataclass
class ProbeResult:
    key_preview: str
    ok: bool
    provider_id: str = ""
    company: str = ""
    model_requested: str = ""
    model_reported: str = ""
    assistant_reply: str = ""
    request_log: dict[str, Any] = field(default_factory=dict)
    response_log: dict[str, Any] = field(default_factory=dict)
    error: str = ""


def preview_key(key: str, show: int = 12) -> str:
    k = key.strip()
    if len(k) <= show + 4:
        return k[:3] + "…" if len(k) > 3 else k
    return f"{k[:show]}…{k[-4:]}"


def redact_headers(headers: dict[str, str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for k, v in headers.items():
        lk = k.lower()
        if lk in ("authorization", "x-api-key", "api-key"):
            out[k] = "***REDACTED***"
        else:
            out[k] = v
    return out


def redact_url(url: str) -> str:
    return re.sub(r"([?&]key=)([^&]+)", r"\1***REDACTED***", url)


def clip_text(s: str) -> str:
    if len(s) <= MAX_BODY_CHARS:
        return s
    return s[: MAX_BODY_CHARS // 2] + "\n… [truncated] …\n" + s[-MAX_BODY_CHARS // 2 :]


def safe_json_body(r: httpx.Response) -> Any:
    try:
        return r.json()
    except Exception:
        return clip_text(r.text)


def _gemini_model_sort_key(model_id: str) -> tuple:
    """Prefer small/fast Gemini chat models; try embeddings and odd endpoints last."""
    u = model_id.lower()
    if "embed" in u:
        return (5, model_id)
    if "tts" in u or "aqa" in u or "imagen" in u or "robotics" in u:
        return (4, model_id)
    if "gemini" in u and "flash" in u:
        return (0, model_id)
    if "gemini" in u and ("pro" in u or "2.5" in u or "2.0" in u or "1.5" in u):
        return (1, model_id)
    if "gemini" in u:
        return (2, model_id)
    return (3, model_id)


def list_gemini_models_for_generate_content(
    client: httpx.Client, api_key: str
) -> tuple[list[str], str]:
    """
    Call ListModels (paginated), return model ids that support generateContent.
    On failure returns ([], error_message).
    """
    k = api_key.strip()
    collected: list[str] = []
    page_token: Optional[str] = None
    list_url = "https://generativelanguage.googleapis.com/v1beta/models"
    while True:
        params: dict[str, Any] = {"key": k, "pageSize": 100}
        if page_token:
            params["pageToken"] = page_token
        try:
            r = client.get(list_url, params=params, timeout=TIMEOUT)
        except httpx.RequestError as e:
            return [], str(e)
        if r.status_code >= 400:
            try:
                body = r.json()
                err = body.get("error", body)
            except Exception:
                err = r.text[:300]
            return [], f"ListModels HTTP {r.status_code}: {err}"
        data = r.json()
        if not isinstance(data, dict):
            return [], "ListModels: unexpected response"
        for m in data.get("models") or []:
            if not isinstance(m, dict):
                continue
            name = str(m.get("name", ""))
            short = name.replace("models/", "", 1) if name.startswith("models/") else name
            if not short:
                continue
            methods = m.get("supportedGenerationMethods")
            if isinstance(methods, list) and "generateContent" in methods:
                collected.append(short)
            elif not methods and "gemini" in short.lower() and "embed" not in short.lower():
                # Older responses without methods: still try likely chat models
                collected.append(short)
        page_token = data.get("nextPageToken")
        if not page_token:
            break
    # Unique, stable order after sort
    seen: set[str] = set()
    ordered: list[str] = []
    for mid in sorted(set(collected), key=_gemini_model_sort_key):
        if mid not in seen:
            seen.add(mid)
            ordered.append(mid)
    return ordered, ""


def post_probe(
    client: httpx.Client,
    *,
    provider_id: str,
    company: str,
    url: str,
    headers: dict[str, str],
    body: dict[str, Any],
    model_requested: str,
    parse_assistant: Callable[[dict[str, Any]], tuple[str, str]],
) -> tuple[bool, ProbeResult]:
    """Returns (success, result with request/response filled)."""
    p = ""  # set by caller on outer KeyReport
    req_headers = dict(headers)
    req_headers.setdefault("Content-Type", "application/json")
    display_url = redact_url(url) if "key=" in url else url
    req_log = {
        "method": "POST",
        "url": display_url,
        "headers": redact_headers(req_headers),
        "json_body": body,
    }
    try:
        r = client.post(url, headers=req_headers, json=body, timeout=TIMEOUT)
    except httpx.RequestError as e:
        return False, ProbeResult(
            "",
            False,
            provider_id,
            company,
            model_requested,
            "",
            "",
            req_log,
            {"error": str(e), "status_code": None},
            str(e),
        )
    resp_body = safe_json_body(r)
    resp_log: dict[str, Any] = {"status_code": r.status_code, "body": resp_body}
    if r.status_code >= 400:
        err = f"HTTP {r.status_code}"
        if isinstance(resp_body, dict) and "error" in resp_body:
            err = f"{err}: {resp_body.get('error')}"
        elif isinstance(resp_body, str):
            err = f"{err}: {clip_text(resp_body)[:500]}"
        return False, ProbeResult(
            "",
            False,
            provider_id,
            company,
            model_requested,
            "",
            "",
            req_log,
            resp_log,
            err,
        )
    if not isinstance(resp_body, dict):
        return False, ProbeResult(
            "",
            False,
            provider_id,
            company,
            model_requested,
            "",
            "",
            req_log,
            resp_log,
            "Unexpected non-JSON response",
        )
    try:
        reply, model_reported = parse_assistant(resp_body)
    except (KeyError, IndexError, TypeError) as e:
        return False, ProbeResult(
            "",
            False,
            provider_id,
            company,
            model_requested,
            "",
            "",
            req_log,
            resp_log,
            f"Parse error: {e}",
        )
    return True, ProbeResult(
        "",
        True,
        provider_id,
        company,
        model_requested,
        model_reported or model_requested,
        reply.strip(),
        req_log,
        resp_log,
        "",
    )


def probe_openai(key: str) -> Optional[ProbeResult]:
    k = key.strip()
    models = ["gpt-4o-mini", "gpt-3.5-turbo"]
    last: Optional[ProbeResult] = None
    with httpx.Client() as client:
        for model in models:
            url = "https://api.openai.com/v1/chat/completions"
            headers = {"Authorization": f"Bearer {k}"}
            body: dict[str, Any] = {
                "model": model,
                "messages": [{"role": "user", "content": USER_PROMPT}],
                "max_tokens": 64,
            }

            def parse_o(data: dict[str, Any]) -> tuple[str, str]:
                ch = data["choices"][0]
                msg = ch["message"]
                return str(msg["content"]), str(data.get("model", model))

            ok, res = post_probe(
                client,
                provider_id="openai",
                company="OpenAI",
                url=url,
                headers=headers,
                body=body,
                model_requested=model,
                parse_assistant=parse_o,
            )
            if ok:
                return res
            last = res
        return last


def probe_anthropic(key: str) -> Optional[ProbeResult]:
    k = key.strip()
    models = [
        "claude-3-5-haiku-20241022",
        "claude-3-haiku-20240307",
    ]
    last: Optional[ProbeResult] = None
    with httpx.Client() as client:
        for model in models:
            url = "https://api.anthropic.com/v1/messages"
            headers = {
                "x-api-key": k,
                "anthropic-version": "2023-06-01",
            }
            body = {
                "model": model,
                "max_tokens": 128,
                "messages": [{"role": "user", "content": USER_PROMPT}],
            }

            def parse_a(data: dict[str, Any]) -> tuple[str, str]:
                parts = data["content"]
                for part in parts:
                    if part.get("type") == "text":
                        return str(part["text"]), str(data.get("model", model))
                raise KeyError("no text content")

            ok, res = post_probe(
                client,
                provider_id="anthropic",
                company="Anthropic",
                url=url,
                headers=headers,
                body=body,
                model_requested=model,
                parse_assistant=parse_a,
            )
            if ok:
                return res
            last = res
        return last


def probe_gemini(key: str) -> Optional[ProbeResult]:
    k = key.strip()
    # If ListModels fails, try a short static list (no deprecated gemini-pro).
    fallback_ids = [
        "gemini-2.0-flash",
        "gemini-2.0-flash-lite",
        "gemini-2.5-flash-preview-05-20",
        "gemini-2.5-pro-preview-05-06",
        "gemini-1.5-flash",
        "gemini-1.5-flash-8b",
        "gemini-1.5-pro",
    ]
    with httpx.Client() as client:
        model_ids, list_err = list_gemini_models_for_generate_content(client, k)
        if not model_ids and list_err:
            le = list_err.lower()
            if any(
                s in le
                for s in (
                    "api key not valid",
                    "invalid api key",
                    "api_key_invalid",
                    "request had invalid authentication",
                )
            ):
                return ProbeResult(
                    "",
                    False,
                    "google_gemini",
                    "Google (Gemini)",
                    error=list_err.strip(),
                )
        if not model_ids:
            model_ids = list(fallback_ids)
            list_note = f" (ListModels unavailable: {list_err})" if list_err else ""
        else:
            list_note = ""
        last: Optional[ProbeResult] = None
        for mid in model_ids:
            url = (
                f"https://generativelanguage.googleapis.com/v1beta/models/"
                f"{mid}:generateContent?key={quote(k, safe='')}"
            )
            body = {"contents": [{"parts": [{"text": USER_PROMPT}]}]}
            headers: dict[str, str] = {}

            def parse_g(data: dict[str, Any]) -> tuple[str, str]:
                cands = data.get("candidates") or []
                if not cands:
                    raise KeyError("candidates")
                parts = cands[0]["content"]["parts"]
                text = "".join(str(p.get("text", "")) for p in parts)
                reported = str(data.get("modelVersion", mid))
                return text, reported

            ok, res = post_probe(
                client,
                provider_id="google_gemini",
                company="Google (Gemini)",
                url=url,
                headers=headers,
                body=body,
                model_requested=mid,
                parse_assistant=parse_g,
            )
            last = res
            if ok:
                return res
        if last and list_note:
            last = ProbeResult(
                last.key_preview,
                last.ok,
                last.provider_id,
                last.company,
                last.model_requested,
                last.model_reported,
                last.assistant_reply,
                last.request_log,
                last.response_log,
                (last.error or "") + list_note,
            )
        return last


def probe_groq(key: str) -> Optional[ProbeResult]:
    k = key.strip()
    models = ["llama-3.1-8b-instant", "llama-3.3-70b-versatile", "mixtral-8x7b-32768"]
    with httpx.Client() as client:
        last: Optional[ProbeResult] = None
        for model in models:
            url = "https://api.groq.com/openai/v1/chat/completions"
            headers = {"Authorization": f"Bearer {k}"}
            body = {
                "model": model,
                "messages": [{"role": "user", "content": USER_PROMPT}],
                "max_tokens": 64,
            }

            def parse_o(data: dict[str, Any]) -> tuple[str, str]:
                ch = data["choices"][0]
                return str(ch["message"]["content"]), str(data.get("model", model))

            ok, res = post_probe(
                client,
                provider_id="groq",
                company="Groq",
                url=url,
                headers=headers,
                body=body,
                model_requested=model,
                parse_assistant=parse_o,
            )
            last = res
            if ok:
                return res
        return last


def probe_mistral(key: str) -> Optional[ProbeResult]:
    k = key.strip()
    models = ["mistral-small-latest", "open-mistral-7b"]
    with httpx.Client() as client:
        last: Optional[ProbeResult] = None
        for model in models:
            url = "https://api.mistral.ai/v1/chat/completions"
            headers = {"Authorization": f"Bearer {k}"}
            body = {
                "model": model,
                "messages": [{"role": "user", "content": USER_PROMPT}],
                "max_tokens": 64,
            }

            def parse_o(data: dict[str, Any]) -> tuple[str, str]:
                ch = data["choices"][0]
                return str(ch["message"]["content"]), str(data.get("model", model))

            ok, res = post_probe(
                client,
                provider_id="mistral",
                company="Mistral AI",
                url=url,
                headers=headers,
                body=body,
                model_requested=model,
                parse_assistant=parse_o,
            )
            last = res
            if ok:
                return res
        return last


def probe_deepseek(key: str) -> Optional[ProbeResult]:
    k = key.strip()
    model = "deepseek-chat"
    with httpx.Client() as client:
        url = "https://api.deepseek.com/v1/chat/completions"
        headers = {"Authorization": f"Bearer {k}"}
        body = {
            "model": model,
            "messages": [{"role": "user", "content": USER_PROMPT}],
            "max_tokens": 64,
        }

        def parse_o(data: dict[str, Any]) -> tuple[str, str]:
            ch = data["choices"][0]
            return str(ch["message"]["content"]), str(data.get("model", model))

        ok, res = post_probe(
            client,
            provider_id="deepseek",
            company="DeepSeek",
            url=url,
            headers=headers,
            body=body,
            model_requested=model,
            parse_assistant=parse_o,
        )
        return res if ok else res


def probe_openrouter(key: str) -> Optional[ProbeResult]:
    k = key.strip()
    models = [
        "openai/gpt-4o-mini",
        "meta-llama/llama-3.1-8b-instruct",
    ]
    with httpx.Client() as client:
        last: Optional[ProbeResult] = None
        for model in models:
            url = "https://openrouter.ai/api/v1/chat/completions"
            headers = {
                "Authorization": f"Bearer {k}",
                "HTTP-Referer": "https://github.com/local/api_key_status",
                "X-Title": "api_key_status",
            }
            body = {
                "model": model,
                "messages": [{"role": "user", "content": USER_PROMPT}],
                "max_tokens": 64,
            }

            def parse_or(data: dict[str, Any]) -> tuple[str, str]:
                ch = data["choices"][0]
                inner = ch.get("message", {})
                return str(inner.get("content", "")), str(
                    data.get("model", ch.get("model", model))
                )

            ok, res = post_probe(
                client,
                provider_id="openrouter",
                company="OpenRouter",
                url=url,
                headers=headers,
                body=body,
                model_requested=model,
                parse_assistant=parse_or,
            )
            last = res
            if ok:
                return res
        return last


def probe_cohere(key: str) -> Optional[ProbeResult]:
    k = key.strip()
    models = ["command-r7b-12-2024", "command-r-plus-08-2024", "command-r"]
    with httpx.Client() as client:
        last: Optional[ProbeResult] = None
        for model in models:
            url = "https://api.cohere.com/v1/chat"
            headers = {"Authorization": f"Bearer {k}"}
            body = {
                "model": model,
                "message": USER_PROMPT,
                "max_tokens": 64,
            }

            def parse_c(data: dict[str, Any]) -> tuple[str, str]:
                return str(data.get("text", "")), str(data.get("model", model))

            ok, res = post_probe(
                client,
                provider_id="cohere",
                company="Cohere",
                url=url,
                headers=headers,
                body=body,
                model_requested=model,
                parse_assistant=parse_c,
            )
            last = res
            if ok:
                return res
        return last


ProbeFn = Callable[[str], Optional[ProbeResult]]

PROVIDER_ORDER_PATTERN: list[tuple[str, re.Pattern[str], ProbeFn]] = [
    ("anthropic", re.compile(r"^sk-ant-"), probe_anthropic),
    ("groq", re.compile(r"^gsk_"), probe_groq),
    ("openrouter", re.compile(r"^sk-or-"), probe_openrouter),
    ("openai", re.compile(r"^sk-(?:proj-)?[a-zA-Z0-9_-]{20,}"), probe_openai),
    ("google_gemini", re.compile(r"^AIza"), probe_gemini),
]


def guess_probe_order(key: str) -> list[ProbeFn]:
    k = key.strip()
    out: list[ProbeFn] = []
    seen: set[int] = set()
    for _pid, pat, fn in PROVIDER_ORDER_PATTERN:
        if pat.match(k):
            fid = id(fn)
            if fid not in seen:
                seen.add(fid)
                out.append(fn)
    if out:
        return out
    if k.startswith("sk-") and not k.startswith("sk-ant") and not k.startswith("sk-or-"):
        return [
            probe_openai,
            probe_deepseek,
            probe_openrouter,
            probe_mistral,
            probe_groq,
        ]
    if len(k) > 40:
        return [probe_mistral, probe_cohere]
    return [
        probe_openai,
        probe_gemini,
        probe_anthropic,
        probe_groq,
        probe_mistral,
        probe_openrouter,
        probe_deepseek,
        probe_cohere,
    ]


def probe_one_key(key: str, verbose: bool) -> ProbeResult:
    k = key.strip()
    p = preview_key(k)
    if not k:
        return ProbeResult("(empty)", False, error="Empty key")
    order = guess_probe_order(k)
    errors: list[str] = []
    last_partial: Optional[ProbeResult] = None
    for fn in order:
        name = fn.__name__.replace("probe_", "")
        res = fn(k)
        if res is None:
            errors.append(f"{name}: no response")
            continue
        res = ProbeResult(
            p,
            res.ok,
            res.provider_id,
            res.company,
            res.model_requested,
            res.model_reported,
            res.assistant_reply,
            res.request_log,
            res.response_log,
            res.error,
        )
        last_partial = res
        if res.ok:
            return res
        errors.append(f"{name}: {res.error}")
        if verbose:
            print(f"[try {name}] failed: {res.error}", file=sys.stderr)
    err = "; ".join(errors) if errors else "No probes run"
    if last_partial:
        return ProbeResult(
            p,
            False,
            last_partial.provider_id,
            last_partial.company,
            last_partial.model_requested,
            last_partial.model_reported,
            "",
            last_partial.request_log,
            last_partial.response_log,
            f"No vendor accepted this key. Last attempt: {err}",
        )
    return ProbeResult(p, False, error=err)


def probe_result_to_api_dict(r: ProbeResult, key_full: str) -> dict[str, Any]:
    """Serialize a probe result for JSON APIs (includes full key string)."""
    return {
        "key": key_full,
        "valid": r.ok,
        "provider_id": r.provider_id,
        "company": r.company,
        "model_requested": r.model_requested,
        "model_reported": r.model_reported,
        "assistant_reply": r.assistant_reply,
        "request": r.request_log,
        "response": r.response_log,
        "error": r.error,
    }


def format_body_for_terminal(obj: Any) -> str:
    if isinstance(obj, (dict, list)):
        return clip_text(json.dumps(obj, indent=2, ensure_ascii=False))
    return clip_text(str(obj))


def format_report(r: ProbeResult, json_mode: bool) -> str:
    if json_mode:
        payload = {
            "key_preview": r.key_preview,
            "valid": r.ok,
            "provider_id": r.provider_id,
            "company": r.company,
            "model_requested": r.model_requested,
            "model_reported_by_api": r.model_reported,
            "assistant_reply": r.assistant_reply,
            "request": r.request_log,
            "response": r.response_log,
            "error": r.error,
        }
        return json.dumps(payload, indent=2, ensure_ascii=False)
    lines = [
        "=" * 72,
        f"Key (preview): {r.key_preview}",
        f"Valid: {'yes' if r.ok else 'no'}",
    ]
    if r.ok:
        lines.extend(
            [
                f"Vendor: {r.company} ({r.provider_id})",
                f"Model used in request: {r.model_requested}",
                f"Model reported in response: {r.model_reported or '(same as request)'}",
                f"Assistant reply: {r.assistant_reply}",
                "",
                "--- HTTP request (secrets redacted) ---",
                format_body_for_terminal(r.request_log),
                "",
                "--- HTTP response ---",
                format_body_for_terminal(r.response_log),
            ]
        )
    else:
        if r.error:
            lines.append(f"Error: {r.error}")
        if r.request_log:
            lines.extend(
                [
                    "",
                    "--- Last request (secrets redacted) ---",
                    format_body_for_terminal(r.request_log),
                ]
            )
        if r.response_log:
            lines.extend(
                [
                    "",
                    "--- Last response ---",
                    format_body_for_terminal(r.response_log),
                ]
            )
    lines.append("")
    return "\n".join(lines)


def load_keys_from_file(path: str) -> list[str]:
    with open(path, encoding="utf-8") as f:
        lines = f.readlines()
    keys: list[str] = []
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        keys.append(line)
    return keys


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Probe AI API keys with a real chat message; print request/response and vendor/model.",
    )
    ap.add_argument("keys", nargs="*", help="One or more API keys (or use --file)")
    ap.add_argument("-f", "--file", metavar="PATH", help="One key per line (# comments ok)")
    ap.add_argument("--json", action="store_true", help="Machine-readable output per key")
    ap.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Log each failed vendor attempt to stderr",
    )
    ap.add_argument("-j", "--jobs", type=int, default=4, help="Parallel keys (default 4)")
    args = ap.parse_args()

    keys: list[str] = list(args.keys)
    if args.file:
        keys.extend(load_keys_from_file(args.file))
    if not keys:
        ap.print_help()
        print("\nExample: python check_keys.py 'sk-...'", file=sys.stderr)
        return 2

    keys = [k.strip() for k in keys if k.strip()]
    if args.jobs <= 1 or len(keys) == 1:
        reports = [probe_one_key(k, args.verbose) for k in keys]
    else:
        with ThreadPoolExecutor(max_workers=min(args.jobs, len(keys))) as ex:
            futures = [ex.submit(probe_one_key, k, args.verbose) for k in keys]
            reports = [f.result() for f in futures]

    if args.json:
        print(json.dumps([json.loads(format_report(r, True)) for r in reports], indent=2))
    else:
        for r in reports:
            print(format_report(r, False))

    bad = sum(1 for r in reports if not r.ok)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
