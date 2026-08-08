#!/usr/bin/env python3
"""MCP stdio server exposing NVIDIA Nemotron as a tool for Claude Code.

Talks to any OpenAI-compatible chat-completions endpoint, so the same server
works against NVIDIA's hosted API (build.nvidia.com), a self-hosted NIM
container, vLLM, or Ollama by changing NEMOTRON_BASE_URL.

Environment:
  NVIDIA_API_KEY    API key from build.nvidia.com. Optional for local endpoints.
  NEMOTRON_BASE_URL Default https://integrate.api.nvidia.com/v1
  NEMOTRON_MODEL    Default nvidia/nemotron-3-super-120b-a12b
  NEMOTRON_TIMEOUT  Request timeout in seconds, default 300.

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

SERVER_INFO = {"name": "nemotron", "version": "0.1.0"}
PREFERRED_PROTOCOL = "2025-06-18"
SUPPORTED_PROTOCOLS = {"2024-11-05", "2025-03-26", PREFERRED_PROTOCOL}

# Nemotron 3 exposes reasoning depth through chat_template_kwargs rather than a
# separate endpoint; "low" trades chain-of-thought length for latency.
REASONING_MODES = {
    "off": {"enable_thinking": False},
    "low": {"enable_thinking": True, "low_effort": True},
    "full": {"enable_thinking": True},
}

TOOLS = [
    {
        "name": "nemotron_generate",
        "description": (
            "Send a prompt to an NVIDIA Nemotron model and return its completion. "
            "Use for bulk or offloadable text work (summarizing many files, drafting, "
            "classification, synthetic data) where a second opinion or a cheaper/local "
            "model is preferable to doing it inline."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {"type": "string", "description": "User message to send."},
                "system": {"type": "string", "description": "Optional system message."},
                "model": {
                    "type": "string",
                    "description": f"Model id. Defaults to NEMOTRON_MODEL ({DEFAULT_MODEL}).",
                },
                "reasoning": {
                    "type": "string",
                    "enum": ["off", "low", "full"],
                    "description": "Reasoning depth. Defaults to 'full'.",
                },
                "reasoning_budget": {
                    "type": "integer",
                    "description": "Max thinking tokens when reasoning is 'full'.",
                },
                "temperature": {"type": "number"},
                "top_p": {"type": "number"},
                "max_tokens": {"type": "integer"},
            },
            "required": ["prompt"],
        },
    },
    {
        "name": "nemotron_list_models",
        "description": "List model ids available at the configured Nemotron endpoint.",
        "inputSchema": {"type": "object", "properties": {}},
    },
]


def base_url() -> str:
    return os.environ.get("NEMOTRON_BASE_URL", DEFAULT_BASE_URL).rstrip("/")


def timeout() -> int:
    try:
        return int(os.environ.get("NEMOTRON_TIMEOUT", DEFAULT_TIMEOUT))
    except ValueError:
        return DEFAULT_TIMEOUT


def request_json(path: str, payload: dict | None = None) -> dict:
    url = f"{base_url()}{path}"
    headers = {"Accept": "application/json"}
    api_key = os.environ.get("NVIDIA_API_KEY", "").strip()
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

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

    mode = args.get("reasoning", "full")
    if mode not in REASONING_MODES:
        raise ValueError(f"'reasoning' must be one of {sorted(REASONING_MODES)}.")

    payload: dict = {
        "model": args.get("model") or os.environ.get("NEMOTRON_MODEL", DEFAULT_MODEL),
        "messages": messages,
        "stream": False,
        "chat_template_kwargs": dict(REASONING_MODES[mode]),
    }
    if mode == "full" and args.get("reasoning_budget") is not None:
        payload["reasoning_budget"] = args["reasoning_budget"]
    for key in ("temperature", "top_p", "max_tokens"):
        if args.get(key) is not None:
            payload[key] = args[key]

    body = request_json("/chat/completions", payload)
    choices = body.get("choices") or []
    if not choices:
        return json.dumps(body, indent=2)

    message = choices[0].get("message") or {}
    text = message.get("content") or ""
    # Some NIM builds return chain-of-thought separately; surface it as context.
    thinking = message.get("reasoning_content")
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


HANDLERS = {"nemotron_generate": generate, "nemotron_list_models": list_models}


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
            hint = " Check that NVIDIA_API_KEY is set and valid."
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
