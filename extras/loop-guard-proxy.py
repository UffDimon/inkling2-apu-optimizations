#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""
Optional, zero-dependency reverse proxy for Neutrino-2 on llama-server.

Not required to test the model (llama-server's built-in WebUI works directly).
Adds four lightweight safeguards discovered during Vega 7 & 680M stress testing:
  1. Thinking-loop & empty control-tag circuit breaker: catches repetitive
     reasoning loops or <|message_model|><|content_thinking|><|end_message|>
     tag loops, aborts the stalled GPU slot, and retries cleanly.
  2. Cross-turn 3-strike identical tool_calls circuit breaker (HF #18): if an
     agent harness lets the model call the exact same tool + arguments twice in
     a row, disables tools on the 3rd turn and prompts a final synthesis.
  3. Simple English prompt prefixes (stripped before sending to the model):
       @code    -> temperature=0.4, reasoning_budget=256
       @think   -> reasoning_budget=2048
       @minimal -> reasoning_budget=64
  4. Safety clamps ensuring max_tokens > reasoning_budget and rescuing
     reasoning_budget=0 -> 64 when tools or response_format are attached.

Usage:
  python3 extras/loop-guard-proxy.py --upstream http://127.0.0.1:8080 --port 8081
  Then open http://127.0.0.1:8081/ in your browser or point OpenAI clients there.
"""
from __future__ import annotations

import argparse
import http.client
import json
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

CONTROL_TAG_RE = re.compile(
    r"<\|(?:message_model|content_thinking|content_message|end_message|thought)\|>"
)


def detect_repetition_loop(text: str, min_repeats: int = 3, min_len: int = 24, max_len: int = 160) -> bool:
    if not text:
        return False
    tail = text[-1000:]
    if len(tail) < min_len * min_repeats:
        return False
    m = re.search(rf"(.{{{min_len},{max_len}}}?)\1{{{min_repeats - 1},}}", tail, re.DOTALL)
    if m:
        unit = m.group(1).strip()
        if len(unit) >= 16 and len(set(unit)) >= 6:
            return True
    return False


def _canonical_tool_sig(tc_list: list) -> tuple[tuple[str, str], ...] | None:
    if not isinstance(tc_list, list) or not tc_list:
        return None
    sigs: list[tuple[str, str]] = []
    for tc in tc_list:
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") or {}
        name = str(fn.get("name") or "")
        raw_args = fn.get("arguments") or ""
        if isinstance(raw_args, str):
            try:
                norm_args = json.dumps(json.loads(raw_args), sort_keys=True, separators=(",", ":"))
            except Exception:
                norm_args = raw_args.strip()
        else:
            norm_args = json.dumps(raw_args, sort_keys=True, separators=(",", ":"))
        if name:
            sigs.append((name, norm_args))
    return tuple(sigs) if sigs else None


def detect_repeated_tool_calls(messages: list, max_identical_turns: int = 2) -> str | None:
    """Return tool name if the trailing assistant tool-call turns repeat identically >= max_identical_turns."""
    assistant_sigs: list[tuple[tuple[str, str], ...]] = []
    for m in reversed(messages):
        if not isinstance(m, dict):
            continue
        role = m.get("role")
        if role == "tool":
            continue
        if role == "assistant":
            sig = _canonical_tool_sig(m.get("tool_calls") or [])
            if sig is None:
                break
            assistant_sigs.append(sig)
            if len(assistant_sigs) >= max_identical_turns:
                if len(set(assistant_sigs[:max_identical_turns])) == 1:
                    return assistant_sigs[0][0][0]
                break
        else:
            break
    return None


def apply_prefixes_and_guards(raw_body: bytes) -> tuple[bytes, dict]:
    data = json.loads(raw_body.decode("utf-8"))
    msgs = data.get("messages") or []
    budget = data.get("reasoning_budget", 256)

    # Check last user message for optional @code / @think / @minimal shortcut
    for m in reversed(msgs):
        if m.get("role") == "user" and isinstance(m.get("content"), str):
            txt = m["content"].lstrip()
            if txt.startswith("@code "):
                m["content"] = txt[6:]
                data["temperature"] = 0.4
                budget = 256
            elif txt.startswith("@think "):
                m["content"] = txt[7:]
                budget = 2048
            elif txt.startswith("@minimal "):
                m["content"] = txt[9:]
                budget = 64
            break

    has_tools = bool(data.get("tools"))
    has_schema = bool(data.get("response_format"))
    is_tool_followup = bool(msgs) and isinstance(msgs[-1], dict) and msgs[-1].get("role") == "tool"

    # Rescue reasoning_budget=0 when tools or structured schemas are active
    # (prevents empty <|content_thinking|> tag loops and announced-but-uncalled tools)
    if isinstance(budget, int) and budget <= 0 and (has_tools or has_schema):
        budget = 64

    # Give role="tool" synthesis turns >= 160 thinking tokens so large multi-tool JSON
    # payloads do not exhaust a tight budget inside <|content_thinking|> and emit blank text
    if is_tool_followup and isinstance(budget, int) and 0 <= budget < 160:
        budget = 160

    # Cross-turn 3-strike identical tool-call circuit breaker (HF #18)
    if has_tools and data.get("tool_choice") != "none":
        repeated_tool = detect_repeated_tool_calls(msgs, max_identical_turns=2)
        if repeated_tool:
            data["tool_choice"] = "none"
            msgs.append({
                "role": "system",
                "content": (
                    f"Loop guard: `{repeated_tool}` was already called twice with identical arguments. "
                    "Do not invoke more tools; answer directly using the tool results above."
                ),
            })
            data["messages"] = msgs

    # Keep reasoning_effort fixed to preserve shortconv prompt cache; vary budget only
    data["reasoning_effort"] = "low"
    data["reasoning_budget"] = budget
    data["reasoning_budget_tokens"] = budget
    kwargs = dict(data.get("chat_template_kwargs") or {})
    kwargs["reasoning_effort"] = "low"
    data["chat_template_kwargs"] = kwargs

    # Ensure max_tokens exceeds reasoning_budget so visible content is never truncated away
    max_tok = data.get("max_tokens")
    if isinstance(max_tok, int) and isinstance(budget, int) and budget > 0 and max_tok <= budget:
        data["max_tokens"] = budget + 128

    return json.dumps(data).encode("utf-8"), data


def make_handler(up_host: str, up_port: int):
    class ProxyHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            pass

        def _forward_generic(self):
            length = int(self.headers.get("Content-Length", "0") or 0)
            body = self.rfile.read(length) if length > 0 else None
            headers = {k: v for k, v in self.headers.items() if k.lower() not in ("host", "connection", "content-length")}
            headers["Host"] = f"{up_host}:{up_port}"
            if body is not None:
                headers["Content-Length"] = str(len(body))
            conn = http.client.HTTPConnection(up_host, up_port, timeout=300)
            try:
                conn.request(self.command, self.path, body=body, headers=headers)
                resp = conn.getresponse()
                data = resp.read()
                self.send_response(resp.status, resp.reason)
                for k, v in resp.getheaders():
                    if k.lower() not in ("transfer-encoding", "connection", "content-length"):
                        self.send_header(k, v)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            finally:
                conn.close()

        def do_GET(self):
            self._forward_generic()

        def do_OPTIONS(self):
            self._forward_generic()

        def do_POST(self):
            if not self.path.startswith("/v1/chat/completions"):
                self._forward_generic()
                return

            length = int(self.headers.get("Content-Length", "0") or 0)
            raw_body = self.rfile.read(length) if length > 0 else b"{}"
            try:
                body, parsed = apply_prefixes_and_guards(raw_body)
            except Exception:
                body, parsed = raw_body, {}

            is_stream = bool(parsed.get("stream"))
            headers = {
                k: v for k, v in self.headers.items()
                if k.lower() not in ("host", "connection", "content-length", "accept-encoding")
            }
            headers["Host"] = f"{up_host}:{up_port}"
            headers["Accept-Encoding"] = "identity"
            headers["Content-Length"] = str(len(body))

            conn = http.client.HTTPConnection(up_host, up_port, timeout=600)
            try:
                conn.request("POST", self.path, body=body, headers=headers)
                resp = conn.getresponse()

                if not is_stream or resp.status != 200:
                    raw_out = resp.read()
                    if resp.status == 200:
                        raw_out = self._guard_non_streaming(raw_out, body, headers)
                    self.send_response(resp.status, resp.reason)
                    self.send_header("Content-Type", resp.getheader("Content-Type") or "application/json")
                    self.send_header("Content-Length", str(len(raw_out)))
                    self.end_headers()
                    self.wfile.write(raw_out)
                    return

                # Streaming SSE with repetition & control-tag loop guard
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()

                think_buf = ""
                content_buf = ""
                emitted_visible = False
                while True:
                    line = resp.readline()
                    if not line:
                        break
                    if line.startswith(b"data: ") and line.strip() != b"data: [DONE]":
                        try:
                            ev = json.loads(line[6:].decode("utf-8"))
                            delta = ev.get("choices", [{}])[0].get("delta", {})
                            rc = delta.get("reasoning_content") or ""
                            dc = delta.get("content") or ""
                            if rc:
                                think_buf = (think_buf + rc)[-1600:]
                            if dc:
                                if CONTROL_TAG_RE.search(dc):
                                    dc = CONTROL_TAG_RE.sub("", dc)
                                    delta["content"] = dc
                                    line = ("data: " + json.dumps(ev) + "\n").encode("utf-8")
                                if dc.strip():
                                    emitted_visible = True
                                content_buf = (content_buf + dc)[-1600:]
                            if rc and not emitted_visible and detect_repetition_loop(think_buf):
                                conn.close()
                                stop_ev = {
                                    "choices": [{"index": 0, "delta": {"content": "\n\n*(Loop guard stopped repetitive reasoning. Try rephrasing or adding @minimal.)*"}, "finish_reason": "stop"}]
                                }
                                self.wfile.write(("data: " + json.dumps(stop_ev) + "\n\ndata: [DONE]\n\n").encode("utf-8"))
                                self.wfile.flush()
                                return
                            if dc and detect_repetition_loop(content_buf, min_repeats=4, min_len=32, max_len=180):
                                conn.close()
                                stop_ev = {
                                    "choices": [{"index": 0, "delta": {"content": "\n\n*(Loop guard stopped repetitive output.)*"}, "finish_reason": "stop"}]
                                }
                                self.wfile.write(("data: " + json.dumps(stop_ev) + "\n\ndata: [DONE]\n\n").encode("utf-8"))
                                self.wfile.flush()
                                return
                        except Exception:
                            pass
                    self.wfile.write(line)
                    self.wfile.flush()
            finally:
                conn.close()

        def _guard_non_streaming(self, raw_out: bytes, body: bytes, headers: dict) -> bytes:
            try:
                j = json.loads(raw_out.decode("utf-8"))
                msg = j.get("choices", [{}])[0].get("message", {})
                ans = (msg.get("content") or "").strip()
                rc = (msg.get("reasoning_content") or "").strip()
                ans_clean = CONTROL_TAG_RE.sub("", ans).strip()
                has_tc = bool(msg.get("tool_calls"))
                tag_loop = bool(ans) and not ans_clean and bool(CONTROL_TAG_RE.search(ans))
                reason_loop = (not ans_clean) and (not has_tc) and bool(rc) and detect_repetition_loop(rc)
                empty_after_think = (not ans_clean) and (not has_tc) and bool(rc)
                if tag_loop or reason_loop or empty_after_think:
                    retry = json.loads(body.decode("utf-8"))
                    retry["stream"] = False
                    retry["reasoning_budget"] = 64
                    retry["reasoning_budget_tokens"] = 64
                    if empty_after_think and retry.get("tools"):
                        retry["tool_choice"] = "none"
                    rbytes = json.dumps(retry).encode("utf-8")
                    rh = dict(headers)
                    rh["Content-Length"] = str(len(rbytes))
                    rcnn = http.client.HTTPConnection(up_host, up_port, timeout=300)
                    try:
                        rcnn.request("POST", self.path, body=rbytes, headers=rh)
                        rresp = rcnn.getresponse()
                        if rresp.status == 200:
                            rj = json.loads(rresp.read().decode("utf-8"))
                            rmsg = rj.get("choices", [{}])[0].get("message", {})
                            rmsg["content"] = CONTROL_TAG_RE.sub("", (rmsg.get("content") or "")).strip()
                            return json.dumps(rj).encode("utf-8")
                    finally:
                        rcnn.close()
                elif ans != ans_clean:
                    msg["content"] = ans_clean
                    return json.dumps(j).encode("utf-8")
            except Exception:
                pass
            return raw_out

    return ProxyHandler


def main():
    p = argparse.ArgumentParser(description="Optional Neutrino-2 loop-guard proxy for llama-server")
    p.add_argument("--upstream", default="http://127.0.0.1:8080", help="llama-server URL (default: http://127.0.0.1:8080)")
    p.add_argument("--host", default="127.0.0.1", help="Listen host (default: 127.0.0.1)")
    p.add_argument("--port", type=int, default=8081, help="Listen port (default: 8081)")
    args = p.parse_args()

    u = urlparse(args.upstream)
    up_host = u.hostname or "127.0.0.1"
    up_port = u.port or 8080
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(up_host, up_port))
    print(f"Neutrino-2 loop-guard proxy listening on http://{args.host}:{args.port} -> http://{up_host}:{up_port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
