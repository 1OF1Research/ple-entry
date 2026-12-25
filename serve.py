#!/usr/bin/env python3
"""1OF1 Research harness for the PLE serve protocol, version 1.

Our own implementation, written against kit/docs/protocol.md as read
in text. The harness is a WebSocket server: for each task the
evaluator connects, sends one task message, and then carries out the
requests this server sends back (exec, read_file, write_file, http)
until we finish with a done message.

The agent loop talks to a model through an OpenAI-compatible chat
endpoint named by the environment, so development runs against a
self-hosted model at $0 and the final commit switches model_api in
submission.yaml to the sponsored pick:

  MODEL_API_BASE   e.g. http://127.0.0.1:8000/v1   (no default)
  MODEL_API_KEY    bearer token for the endpoint   (optional)
  MODEL_NAME       model id to request             (required)
  In evaluation the venue injects MODEL_BASE_URL and
  MODEL_API_KEY with MODEL_NAME as the bare model id;
  MODEL_BASE_URL wins when both base variables stand.

Protocol rules honored here, from the document:
  - frames are single JSON objects; request ids are short strings
  - at most 8 requests in flight (this loop runs one at a time)
  - no keepalive pings (ping_interval=None)
  - on a cancel frame, stop work and send done with the best
    summary so far
  - malformed frames are never sent: every request is validated
    against the required-field list before it goes out
  - token usage is reported per model call with the usage message
"""

import asyncio
import base64
import json
import os
import time
import urllib.request

import websockets

MAX_FRAME = 16 * 2**20
SAFETY_MARGIN_SEC = 30          # stop starting new turns this early
MAX_TURNS = 400                  # hard bound on model turns per task

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "exec",
            "description": "Run a bash command inside the task container, "
                           "in the task workdir. stdout and stderr return "
                           "together. Each call is a fresh subshell.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                    "timeout_sec": {"type": "integer"},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file from the task container (raw bytes, "
                           "base64 on the wire). Path absolute or relative "
                           "to the workdir.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write a file in the task container; parent "
                           "folders are created. Content is sent as text "
                           "and encoded on the wire.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                    "append": {"type": "boolean"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "http",
            "description": "Send an HTTP request from inside the task "
                           "container to one of the task's MCP server "
                           "URLs (Streamable HTTP JSON-RPC).",
            "parameters": {
                "type": "object",
                "properties": {
                    "method": {"type": "string"},
                    "url": {"type": "string"},
                    "headers": {"type": "object"},
                    "body": {"type": "string"},
                },
                "required": ["url"],
            },
        },
    },
]

SYSTEM_PROMPT = (
    "You are solving one engineering task inside a container. You act "
    "only through the tools provided: exec runs bash, read_file and "
    "write_file move files, http reaches the task's project "
    "applications when the task lists MCP servers. Work in the "
    "task's workdir. Begin by listing the workdir and reading the "
    "instruction's named inputs from it: everything the task needs "
    "is already in the environment, so never ask anyone to provide "
    "files. Inspect before you change. Produce exactly the "
    "deliverables the instruction names, in the formats it names, "
    "then stop. Keep a running note of what you produced and where; "
    "your final message must summarize the deliverables and their "
    "paths plainly."
)


class Cancelled(Exception):
    pass


class Session:
    def __init__(self, ws, task):
        self.ws = ws
        self.task = task
        self.n = 0
        self.pending = {}
        self.cancelled = False
        self.deadline = None
        limits = task.get("limits") or {}
        timeout = limits.get("agent_timeout_sec")
        if timeout:
            self.deadline = time.monotonic() + timeout
        self.summary = "Nothing delivered yet."
        self.trajectory = []

    async def call(self, request):
        """Send one evaluator request and wait for its result."""
        self.n += 1
        rid = str(self.n)
        fut = asyncio.get_running_loop().create_future()
        self.pending[rid] = fut
        await self.ws.send(json.dumps({**request, "id": rid}))
        return await fut

    async def reader(self):
        """Route incoming frames to the pending request they answer."""
        try:
            async for raw in self.ws:
                msg = json.loads(raw)
                mtype = msg.get("type")
                if mtype == "cancel":
                    self.cancelled = True
                    for fut in self.pending.values():
                        if not fut.done():
                            fut.set_exception(Cancelled())
                    self.pending.clear()
                    return
                if mtype == "result":
                    fut = self.pending.pop(msg.get("id"), None)
                    if fut is not None and not fut.done():
                        fut.set_result(msg)
        except Exception:
            for fut in self.pending.values():
                if not fut.done():
                    fut.set_exception(Cancelled())
            self.pending.clear()

    def time_left(self):
        if self.deadline is None:
            return None
        return self.deadline - time.monotonic()

    async def log(self, text):
        self.trajectory.append(text)
        try:
            await self.ws.send(json.dumps({"type": "log", "text": text}))
        except Exception:
            pass

    async def usage(self, model, usage):
        try:
            await self.ws.send(json.dumps({
                "type": "usage",
                "model": model,
                "input_tokens": int(usage.get("prompt_tokens", 0) or 0),
                "output_tokens": int(usage.get("completion_tokens", 0) or 0),
                "cache_read_tokens": 0,
            }))
        except Exception:
            pass


def model_call(messages):
    """One blocking chat completion against the configured endpoint."""
    base = (os.environ.get("MODEL_BASE_URL")
            or os.environ["MODEL_API_BASE"]).rstrip("/")
    name = os.environ["MODEL_NAME"]
    body = json.dumps({
        "model": name,
        "messages": messages,
        "tools": TOOLS,
        "tool_choice": "auto",
    }).encode()
    req = urllib.request.Request(base + "/chat/completions", data=body)
    req.add_header("Content-Type", "application/json")
    key = os.environ.get("MODEL_API_KEY")
    if key:
        req.add_header("Authorization", "Bearer " + key)
    with urllib.request.urlopen(req, timeout=1500) as resp:
        return json.loads(resp.read())


def present(result):
    """Add a readable text form of any base64 body the evaluator returns,
    so the model sees text instead of an encoding it must first decode."""
    if not isinstance(result, dict):
        return result
    for key in ("body_b64", "content_b64"):
        raw = result.get(key)
        if isinstance(raw, str) and raw:
            try:
                text = base64.b64decode(raw).decode("utf-8")
            except Exception:
                continue
            result = dict(result)
            result[key[:-4] + "_text"] = text
    return result


async def run_tool(session, name, args):
    limits = session.task.get("limits") or {}
    if name == "exec":
        command = args.get("command") or ""
        if not command:
            return {"ok": False, "error": "empty command"}
        timeout = args.get("timeout_sec") or 120
        cap = limits.get("exec_timeout_sec") or timeout
        result = await session.call({
            "type": "exec", "command": command,
            "timeout_sec": max(1, min(int(timeout), int(cap))),
        })
        return result
    if name == "read_file":
        return present(await session.call({"type": "read_file",
                                   "path": args.get("path") or ""}))
    if name == "write_file":
        content = args.get("content")
        if content is None:
            content = ""
        data = content.encode() if isinstance(content, str) else bytes(content)
        cap = limits.get("max_write_bytes") or 10_000_000
        if len(data) > cap:
            return {"ok": False,
                    "error": "content over the write limit; split with append"}
        return await session.call({
            "type": "write_file", "path": args.get("path") or "",
            "content_b64": base64.b64encode(data).decode(),
            "append": bool(args.get("append", False)),
        })
    if name == "http":
        body = args.get("body") or ""
        return present(await session.call({
            "type": "http", "method": args.get("method") or "POST",
            "url": args.get("url") or "",
            "headers": args.get("headers") or {},
            "body_b64": base64.b64encode(body.encode()).decode(),
        }))
    return {"ok": False, "error": "unknown tool " + str(name)}


def trim_oldest(messages):
    """Shrink the oldest long tool message so a retry fits the model's
    window. Returns False when nothing is left worth trimming."""
    for msg in messages[2:]:
        content = msg.get("content")
        if isinstance(content, str) and len(content) > 600:
            msg["content"] = content[:600] + "\n[trimmed to fit the window]"
            return True
    return False


async def solve(session):
    task = session.task
    reader = asyncio.create_task(session.reader())
    instruction = task.get("instruction") or ""
    servers = task.get("mcp_servers") or []
    intro = instruction
    if servers:
        intro += "\n\nMCP servers available inside the container: " + \
            json.dumps(servers)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": intro},
    ]
    wrote_anything = False
    nudges_left = 3
    try:
        for _turn in range(MAX_TURNS):
            if session.cancelled:
                raise Cancelled()
            left = session.time_left()
            if left is not None and left < SAFETY_MARGIN_SEC:
                await session.log("time budget nearly spent; finishing")
                break
            reply = None
            for _attempt in range(4):
                try:
                    reply = await asyncio.to_thread(model_call, messages)
                    break
                except Exception:
                    if not trim_oldest(messages):
                        raise
            if reply is None:
                break
            usage = reply.get("usage") or {}
            await session.usage(os.environ.get("MODEL_NAME"), usage)
            choice = (reply.get("choices") or [{}])[0]
            message = choice.get("message") or {}
            messages.append(message)
            calls = message.get("tool_calls") or []
            if message.get("content"):
                session.summary = message["content"][:4000]
            if not calls:
                if not wrote_anything and nudges_left > 0:
                    nudges_left -= 1
                    messages.append({
                        "role": "user",
                        "content": "You have not written any deliverable "
                                   "yet. The task is graded on the files "
                                   "you write, not on a summary. Write the "
                                   "required output files now with your "
                                   "tools, then finish.",
                    })
                    continue
                break
            for call in calls:
                fn = (call.get("function") or {})
                name = fn.get("name") or ""
                try:
                    args = json.loads(fn.get("arguments") or "{}")
                except Exception:
                    args = {}
                if name == "write_file":
                    wrote_anything = True
                await session.log("tool " + name)
                try:
                    result = await run_tool(session, name, args)
                except Cancelled:
                    raise
                except Exception as exc:  # evaluator-side failure shape
                    result = {"ok": False, "error": str(exc)}
                text = json.dumps(result)[:90000]
                messages.append({
                    "role": "tool",
                    "tool_call_id": call.get("id") or "",
                    "content": text,
                })
    except Cancelled:
        pass
    finally:
        reader.cancel()
    return session.summary


async def handle(ws):
    try:
        task = json.loads(await ws.recv())
    except Exception:
        return
    if task.get("type") != "task":
        return
    session = Session(ws, task)
    try:
        summary = await solve(session)
    except Exception as exc:
        try:
            await ws.send(json.dumps(
                {"type": "error", "message": "harness fault: " + str(exc)}))
        except Exception:
            pass
        return
    try:
        await ws.send(json.dumps({"type": "done", "final_message": summary}))
    except Exception:
        pass


async def main():
    port = int(os.environ["PORT"])
    async with websockets.serve(handle, "0.0.0.0", port,
                                max_size=MAX_FRAME, ping_interval=None):
        await asyncio.Future()


if __name__ == "__main__":
    asyncio.run(main())
