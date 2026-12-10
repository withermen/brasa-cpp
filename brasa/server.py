"""Zero-dependency OpenAI-compatible API server for Brasa-CPP (.bcp & Fuego models).

Supports:
  - GET  /health
  - GET  /v1/models
  - POST /v1/chat/completions  (stream=true SSE & stream=false JSON)
  - POST /v1/completions       (stream=true SSE & stream=false JSON)
"""
from __future__ import annotations

import json
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from .engine import load


def _make_handler(model: Any, model_name: str, lock: threading.Lock):
    class OpenAIHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(body)

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:
            if self.path in ("/health", "/"):
                info = model.info() if hasattr(model, "info") else model.get_status()
                self._send_json(200, {"status": "ok", "model": model_name, "info": info})
                return
            if self.path == "/v1/models":
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [{"id": model_name, "object": "model", "created": int(time.time()), "owned_by": "brasa-cpp"}],
                    },
                )
                return
            self._send_json(404, {"error": {"message": f"Not found: {self.path}"}})

        def _read_json(self) -> dict[str, Any]:
            n = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(n) if n > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def _write_sse(self, obj: dict[str, Any] | str) -> None:
            data = obj if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False)
            chunk = f"data: {data}\n\n".encode("utf-8")
            self.wfile.write(chunk)
            self.wfile.flush()

        def do_POST(self) -> None:
            if self.path not in ("/v1/chat/completions", "/v1/completions"):
                self._send_json(404, {"error": {"message": f"Not found: {self.path}"}})
                return

            req = self._read_json()
            is_chat = self.path == "/v1/chat/completions"
            stream = bool(req.get("stream", False))
            max_tokens = int(req.get("max_tokens", 512))
            temperature = float(req.get("temperature", 0.7))
            top_p = float(req.get("top_p", 0.9))
            reasoning_effort = str(req.get("reasoning_effort", "off"))
            cid = f"brasa-{uuid.uuid4().hex[:12]}"
            created = int(time.time())

            if is_chat:
                messages = req.get("messages", [{"role": "user", "content": ""}])
                gen_fn = lambda: model.chat_stream(
                    messages, max_new_tokens=max_tokens, temperature=temperature,
                    top_p=top_p, reasoning_effort=reasoning_effort,
                )
            else:
                prompt = req.get("prompt", "")
                if isinstance(prompt, list):
                    prompt = prompt[0] if prompt else ""
                gen_fn = lambda: model.generate_stream(
                    prompt, max_new_tokens=max_tokens, temperature=temperature,
                    top_p=top_p, reasoning_effort=reasoning_effort,
                )

            if stream:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                with lock:
                    for delta in gen_fn():
                        if is_chat:
                            pkt = {
                                "id": cid,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_name,
                                "choices": [{"index": 0, "delta": {"content": delta}, "finish_reason": None}],
                            }
                        else:
                            pkt = {
                                "id": cid,
                                "object": "text_completion",
                                "created": created,
                                "model": model_name,
                                "choices": [{"index": 0, "text": delta, "finish_reason": None}],
                            }
                        self._write_sse(pkt)
                    end_pkt = {
                        "id": cid,
                        "object": "chat.completion.chunk" if is_chat else "text_completion",
                        "created": created,
                        "model": model_name,
                        "choices": [{"index": 0, "delta": {} if is_chat else None, "text": "" if not is_chat else None, "finish_reason": "stop"}],
                    }
                    self._write_sse(end_pkt)
                    self._write_sse("[DONE]")
                return

            with lock:
                full_text = "".join(gen_fn())

            if is_chat:
                self._send_json(
                    200,
                    {
                        "id": cid,
                        "object": "chat.completion",
                        "created": created,
                        "model": model_name,
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": full_text}, "finish_reason": "stop"}],
                    },
                )
            else:
                self._send_json(
                    200,
                    {
                        "id": cid,
                        "object": "text_completion",
                        "created": created,
                        "model": model_name,
                        "choices": [{"index": 0, "text": full_text, "finish_reason": "stop"}],
                    },
                )

    return OpenAIHandler


def create_server(model_path_or_repo: str, host: str = "127.0.0.1", port: int = 8000, model_name: str | None = None) -> tuple[ThreadingHTTPServer, Any]:
    """Create an OpenAI-compatible HTTP server instance (for embedding or testing)."""
    model = load(model_path_or_repo)
    name = model_name or str(model_path_or_repo).replace("\\", "/").split("/")[-1]
    lock = threading.Lock()
    srv = ThreadingHTTPServer((host, port), _make_handler(model, name, lock))
    return srv, model


def serve(model_path_or_repo: str, host: str = "127.0.0.1", port: int = 8000, model_name: str | None = None) -> None:
    """Start the OpenAI-compatible Brasa API server (blocking)."""
    srv, model = create_server(model_path_or_repo, host=host, port=port, model_name=model_name)
    print(f"[Brasa] OpenAI API server listening at http://{host}:{port}/v1", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
        if hasattr(model, "close"):
            model.close()
