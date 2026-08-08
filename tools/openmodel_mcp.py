#!/usr/bin/env python3
"""MCP stdio server exposing an open-weights model as a tool for Claude Code.

Talks to any OpenAI-compatible chat-completions endpoint, so one server covers
NVIDIA's hosted API, OpenRouter/Together/Fireworks/Baseten, a self-hosted NIM
container, vLLM, or Ollama. Register it once per model in .mcp.json.

Open-weights models disagree about how to control reasoning depth, so the
depth is expressed on one canonical scale here and rendered into whichever
dialect the endpoint expects (see REASONING_SCALE / render_reasoning).

Environment:
  MODEL_API_KEY       Bearer token. Optional for local endpoints. Falls back to
                      NVIDIA_API_KEY or OPENROUTER_API_KEY if unset.
  MODEL_BASE_URL      Default https://integrate.api.nvidia.com/v1
  MODEL_ID            Model identifier to send. Required in practice.
  MODEL_REASONING     Reasoning dialect: 'effort' (default) or 'nemotron'.
  MODEL_TIMEOUT       Request timeout in seconds, default 300.

Depends only on the standard library.
"""

from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request

DEFAULT_BASE_URL = "https://integrate.api.nvidia.com/v1"
DEFAULT_MODEL = "nvidia/nemotron-3-super-120b-a12b"
DEFAULT_TIMEOUT = 300
DEFAULT_REASONING = "high"

SERVER_INFO = {"name": "openmodel", "version": "0.2.0"}
PREFERRED_PROTOCOL = "2025-06-18"
SUPPORTED_PROTOCOLS = {"2024-11-05", "2025-03-26", PREFERRED_PROTOCOL}

# Canonical reasoning depths, ordered shallow to deep. Inkling's reasoning_effort
# uses exactly these names, so the 'effort' dialect passes them through.
REASONING_SCALE = ["none", "minimal", "low", "medium", "high", "xhigh", "max"]

# Accepted spellings that aren't on the canonical scale.
REASONING_ALIASES = {"off": "none", "full": "high", "on": "high"}


def normalize_reasoning(value: str) -> str:
    key = str(value).strip().lower()
    key = REASONING_ALIASES.get(key, key)
    if key not in REASONING_SCALE:
        allowed = ", ".join(REASONING_SCALE + sorted(REASONING_ALIASES))
        raise ValueError(f"'reasoning' must be one of: {allowed}")
    return key


def render_reasoning(depth: str, budget: int | None, payload: dict) -> None:
    """Write the endpoint-specific reasoning controls into payload."""
    dialect = os.environ.get("MODEL_REASONING", "effort").strip().lower()

    if dialect == "nemotron":
        # Nemotron 3 controls depth through the chat template, not a scalar.
        if depth in ("none", "minimal"):
            payload["chat_template_kwargs"] = {"enable_thinking": False}
            return
        if depth == "low":
            payload["chat_template_kwargs"] = {"enable_thinking": True, "low_effort": True}
            return
        payload["chat_template_kwargs"] = {"enable_thinking": True}
        if budget is not None:
            payload["reasoning_budget"] = budget
        return

    if dialect != "effort":
        raise ValueError(f"MODEL_REASONING must be 'effort' or 'nemotron', got {dialect!r}")

    payload["reasoning_effort"] = depth
    if budget is not None:
        payload["reasoning_budget"] = budget


TOOLS = [
    {
        "name": "generate",
        "description": (
            "Send a prompt to this server's open-weights model and return its completion. "
            "Use for bulk or offloadable text work (summarizing many files, drafting, "
            "classification, synthetic data) and for a second opinion from a different "
            "model family. Text in, text out."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {"type": "string", "description": "User message to send."},
                "system": {"type": "string", "description": "Optional system message."},
                "model": {
                    "type": "string",
                    "description": "Model id. Defaults to this server's MODEL_ID.",
                },
                "reasoning": {
                    "type": "string",
                    "enum": REASONING_SCALE,
                    "description": (
                        f"Reasoning depth, shallow to deep. Defaults to '{DEFAULT_REASONING}'. "
                        "Translated to whatever the endpoint expects."
                    ),
                },
                "reasoning_budget": {
                    "type": "integer",
                    "description": "Optional cap on thinking tokens.",
                },
                "temperature": {"type": "number"},
                "top_p": {"type": "number"},
                "max_tokens": {"type": "integer"},
            },
            "required": ["prompt"],
        },
    },
    {
        "name": "list_models",
        "description": "List model ids available at this server's configured endpoint.",
        "inputSchema": {"type": "object", "properties": {}},
    },
]


def base_url() -> str:
    return os.environ.get("MODEL_BASE_URL", DEFAULT_BASE_URL).rstrip("/")


def api_key() -> str:
    for name in ("MODEL_API_KEY", "NVIDIA_API_KEY", "OPENROUTER_API_KEY"):
        value = os.environ.get(name, "").strip()
        if value:
            return value
    return ""


def timeout() -> int:
    try:
        return int(os.environ.get("MODEL_TIMEOUT", DEFAULT_TIMEOUT))
    except ValueError:
        return DEFAULT_TIMEOUT


def request_json(path: str, payload: dict | None = None) -> dict:
    url = f"{base_url()}{path}"
    headers = {"Accept": "application/json"}
    key = api_key()
    if key:
        headers["Authorization"] = f"Bearer {key}"

    data = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"

    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout()) as resp:
        return json.loads(resp.read().decode("utf-8"))


def generate(args: dict) -> str:
    prompt = args.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("'prompt' is required and must be a non-empty string.")

    messages = []
    system = args.get("system")
    if isinstance(system, str) and system.strip():
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    payload: dict = {
        "model": args.get("model") or os.environ.get("MODEL_ID", DEFAULT_MODEL),
        "messages": messages,
        "stream": False,
    }
    render_reasoning(
        normalize_reasoning(args.get("reasoning") or DEFAULT_REASONING),
        args.get("reasoning_budget"),
        payload,
    )
    for key in ("temperature", "top_p", "max_tokens"):
        if args.get(key) is not None:
            payload[key] = args[key]

    body = request_json("/chat/completions", payload)
    choices = body.get("choices") or []
    if not choices:
        return json.dumps(body, indent=2)

    message = choices[0].get("message") or {}
    text = message.get("content") or ""
    # Some endpoints return chain-of-thought separately; surface it as context.
    thinking = message.get("reasoning_content") or message.get("reasoning")
    if thinking:
        text = f"<reasoning>\n{thinking}\n</reasoning>\n\n{text}"
    usage = body.get("usage") or {}
    if usage:
        text += f"\n\n---\ntokens: {json.dumps(usage)}"
    return text.strip() or "(empty response)"


def list_models(_args: dict) -> str:
    body = request_json("/models")
    ids = [m.get("id", "?") for m in body.get("data", [])]
    if not ids:
        return "No models reported by the endpoint."
    return "\n".join(sorted(ids))


HANDLERS = {"generate": generate, "list_models": list_models}


def call_tool(params: dict) -> dict:
    name = params.get("name")
    handler = HANDLERS.get(name)
    if handler is None:
        return text_result(f"Unknown tool: {name}", is_error=True)

    try:
        return text_result(handler(params.get("arguments") or {}))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:2000]
        hint = ""
        if exc.code in (401, 403):
            hint = " Check that this server's API key is set and valid."
        return text_result(f"HTTP {exc.code} from {base_url()}: {detail}{hint}", is_error=True)
    except urllib.error.URLError as exc:
        return text_result(f"Could not reach {base_url()}: {exc.reason}", is_error=True)
    except Exception as exc:  # surfaced to the caller rather than killing the server
        return text_result(f"{type(exc).__name__}: {exc}", is_error=True)


def text_result(text: str, is_error: bool = False) -> dict:
    return {"content": [{"type": "text", "text": text}], "isError": is_error}


def handle(method: str, params: dict) -> dict:
    if method == "initialize":
        requested = params.get("protocolVersion")
        version = requested if requested in SUPPORTED_PROTOCOLS else PREFERRED_PROTOCOL
        return {
            "protocolVersion": version,
            "capabilities": {"tools": {}},
            "serverInfo": SERVER_INFO,
        }
    if method == "tools/list":
        return {"tools": TOOLS}
    if method == "tools/call":
        return call_tool(params)
    if method == "ping":
        return {}
    raise LookupError(method)


def main() -> int:
    out = sys.stdout
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            message = json.loads(line)
        except json.JSONDecodeError:
            continue

        msg_id = message.get("id")
        method = message.get("method", "")
        try:
            result = handle(method, message.get("params") or {})
            response = {"jsonrpc": "2.0", "id": msg_id, "result": result}
        except LookupError:
            if msg_id is None:  # unknown notification, nothing to answer
                continue
            response = {
                "jsonrpc": "2.0",
                "id": msg_id,
                "error": {"code": -32601, "message": f"Method not found: {method}"},
            }
        except Exception as exc:
            if msg_id is None:
                continue
            response = {
                "jsonrpc": "2.0",
                "id": msg_id,
                "error": {"code": -32603, "message": f"{type(exc).__name__}: {exc}"},
            }

        if msg_id is None:  # notifications get no reply
            continue
        out.write(json.dumps(response) + "\n")
        out.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
