#!/usr/bin/env python3
"""FastAPI web version of the E2B + OpenRouter agent.

Per-session E2B sandbox + in-memory session history.
Endpoints:
  GET  /health   -> {"ok": true, "keys_configured": bool}
  GET  /         -> standalone chat test page (web/static/index.html)
  POST /api/chat -> runs the agent loop for a session; 503 when keys absent.

Keys (E2B_API_KEY, OPENROUTER_API_KEY) and the optional APP_SECRET come from
the environment / hosting platform secrets only. Never hardcoded.
"""
import asyncio
import json
import os
import uuid

import httpx
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel

# ---------------------------------------------------------------- cost knobs
MAX_STEPS = 15
MAX_TASKS_PER_SESSION = 25
MAX_CONCURRENT = 5
SANDBOX_TIMEOUT = 300
ALLOWED_MODELS = [
    "meta/muse-wonder",
    "openai/gpt-4o-mini",
    "google/gemini-flash-1.5",
    "deepseek/deepseek-chat",
    "meta-llama/llama-3.3-70b-instruct:free",
    "anthropic/claude-sonnet-4",
]
DEFAULT_MODEL = "meta/muse-wonder"
# ---------------------------------------------------------------------------

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "run_code",
            "description": "Run Python code in the E2B sandbox and return its output.",
            "parameters": {
                "type": "object",
                "properties": {"code": {"type": "string", "description": "Python code to run"}},
                "required": ["code"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_command",
            "description": "Run a shell command in the E2B sandbox and return stdout/stderr.",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string", "description": "Shell command to run"}},
                "required": ["command"],
            },
        },
    },
]

SYSTEM_PROMPT = (
    "You are an AI agent with access to a secure E2B cloud sandbox. "
    "Use run_code to run Python and run_command to run shell commands in the sandbox. "
    "Work step by step, check your results, and give a clear final answer."
)

app = FastAPI(title="E2B Agent")

# session_id -> {"sandbox": Sandbox|None, "messages": [...], "tasks": int}
sessions = {}
_semaphore = asyncio.Semaphore(MAX_CONCURRENT)


def keys_configured():
    return bool(os.environ.get("E2B_API_KEY") and os.environ.get("OPENROUTER_API_KEY"))


def check_app_secret(x_app_secret):
    expected = os.environ.get("APP_SECRET")
    if expected and x_app_secret != expected:
        raise HTTPException(status_code=401, detail="Bad app secret")


class ChatRequest(BaseModel):
    message: str
    session_id: str | None = None
    model: str | None = None


def sandbox_run_code(sandbox, code):
    execution = sandbox.run_code(code)
    parts = []
    if execution.logs and execution.logs.stdout:
        parts.append("".join(execution.logs.stdout))
    if execution.logs and execution.logs.stderr:
        parts.append("[stderr]\n" + "".join(execution.logs.stderr))
    if execution.error:
        parts.append(f"[error] {execution.error.name}: {execution.error.value}")
    if execution.results:
        for r in execution.results:
            if getattr(r, "text", None):
                parts.append(r.text)
    return "\n".join(parts).strip() or "(no output)"


def sandbox_run_command(sandbox, command):
    result = sandbox.commands.run(command)
    parts = []
    if result.stdout:
        parts.append(result.stdout)
    if result.stderr:
        parts.append("[stderr]\n" + result.stderr)
    parts.append(f"[exit code: {result.exit_code}]")
    return "\n".join(parts).strip()


async def call_model(model, messages):
    async with httpx.AsyncClient(timeout=120) as client:
        resp = await client.post(
            OPENROUTER_URL,
            headers={
                "Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}",
                "Content-Type": "application/json",
            },
            json={"model": model, "messages": messages, "tools": TOOLS, "tool_choice": "auto"},
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]


@app.get("/health")
async def health():
    return {"ok": True, "keys_configured": keys_configured()}


@app.get("/")
async def index():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


@app.post("/api/chat")
async def chat(payload: ChatRequest, request: Request, x_app_secret: str | None = Header(default=None)):
    check_app_secret(x_app_secret)
    if not keys_configured():
        raise HTTPException(status_code=503, detail="keys not configured")

    model = payload.model or DEFAULT_MODEL
    if model not in ALLOWED_MODELS:
        raise HTTPException(status_code=400, detail=f"Model not allowed: {model}")

    session_id = payload.session_id or str(uuid.uuid4())
    session = sessions.setdefault(
        session_id,
        {
            "sandbox": None,
            "messages": [{"role": "system", "content": SYSTEM_PROMPT}],
            "tasks": 0,
        },
    )
    if session["tasks"] >= MAX_TASKS_PER_SESSION:
        raise HTTPException(
            status_code=429,
            detail=f"Session task limit reached ({MAX_TASKS_PER_SESSION}). Start a new session.",
        )
    async with _semaphore:
        session["tasks"] += 1
        if session["sandbox"] is None:
            from e2b_code_interpreter import Sandbox

            session["sandbox"] = await asyncio.to_thread(
                Sandbox.create, api_key=os.environ["E2B_API_KEY"], timeout=SANDBOX_TIMEOUT
            )
        sandbox = session["sandbox"]
        session["messages"].append({"role": "user", "content": payload.message})
        trail = []

        for _step in range(MAX_STEPS):
            message = await call_model(model, session["messages"])
            session["messages"].append(message)
            tool_calls = message.get("tool_calls") or []
            if not tool_calls:
                return {
                    "reply": message.get("content") or "",
                    "session_id": session_id,
                    "model": model,
                    "trail": trail,
                }
            for call in tool_calls:
                name = call["function"]["name"]
                try:
                    arguments = json.loads(call["function"].get("arguments") or "{}")
                except json.JSONDecodeError:
                    arguments = {}
                trail.append({"tool": name, "arguments": arguments})
                try:
                    if name == "run_code":
                        output = await asyncio.to_thread(
                            sandbox_run_code, sandbox, arguments.get("code", "")
                        )
                    elif name == "run_command":
                        output = await asyncio.to_thread(
                            sandbox_run_command, sandbox, arguments.get("command", "")
                        )
                    else:
                        output = f"Unknown tool: {name}"
                except Exception as exc:
                    output = f"Tool error: {exc}"
                session["messages"].append(
                    {"role": "tool", "tool_call_id": call["id"], "name": name, "content": output[:8000]}
                )

        return {
            "reply": f"Stopped: reached the {MAX_STEPS}-step cap without a final answer.",
            "session_id": session_id,
            "model": model,
            "trail": trail,
        }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "7860")))
