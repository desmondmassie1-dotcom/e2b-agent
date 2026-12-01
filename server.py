#!/usr/bin/env python3
"""FastAPI web version of the E2B + OpenRouter agent.

Per-session E2B sandbox + in-memory session history.
Endpoints:
  GET  /health        -> {"ok": true, "keys_configured": bool, ...}
  GET  /                -> standalone chat test page (web/static/index.html)
  POST /api/chat        -> runs the agent loop for a session; 503 when keys absent.
  POST /api/work        -> v2: start a Claude Code job in a VISIBLE E2B desktop
                           sandbox; returns {job_id, sandbox_id, stream_url}.
  GET  /api/work/{id}   -> v2: poll job status, log tail, result, stream URL.

Keys (E2B_API_KEY, OPENROUTER_API_KEY, ANTHROPIC_API_KEY) and the optional
APP_SECRET come from the environment / hosting platform secrets only. Never
hardcoded, never logged, never returned to clients.
"""
import asyncio
import json
import os
import shlex
import threading
import time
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


def anthropic_configured():
    return bool(os.environ.get("ANTHROPIC_API_KEY"))


def openrouter_configured():
    return bool(os.environ.get("OPENROUTER_API_KEY"))


@app.get("/health")
async def health():
    return {
        "ok": True,
        "keys_configured": keys_configured(),
        "anthropic_configured": anthropic_configured(),
        "openrouter_configured": openrouter_configured(),
    }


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


# ------------------------------------------------------------ work mode (v2)
# Claude Code running inside a VISIBLE E2B desktop sandbox (stock "desktop"
# template: Xfce + x11vnc + noVNC). The job runs `claude -p` headless in
# /home/user/work; its stream-json output is formatted into a live log, which
# is also mirrored to a file in the sandbox that a terminal window on the
# desktop tails — so the noVNC stream shows the work as it happens.
#
# Providers (chosen per job):
#   anthropic  — ANTHROPIC_API_KEY from the server env, direct Anthropic API.
#   openrouter — Claude Code pointed at OpenRouter's Anthropic-compatible
#                endpoint, per OpenRouter's official Claude Code integration
#                doc: ANTHROPIC_BASE_URL=https://openrouter.ai/api (NOT
#                /api/v1), the OpenRouter key as ANTHROPIC_AUTH_TOKEN, and
#                ANTHROPIC_API_KEY explicitly blanked.
# Provider keys are passed only in the claude process env inside the sandbox.

WORK_DIR = "/home/user/work"
WORK_LOG_PATH = "/home/user/work/job.log"
WORK_SANDBOX_TIMEOUT = 3600  # seconds; E2B Hobby caps a sandbox at 1 hour
WORK_COMMAND_TIMEOUT = 3300  # seconds; claude run cap, inside the sandbox cap
WORK_INSTALL_TIMEOUT = 600  # seconds; Claude Code install cap
MAX_CONCURRENT_WORK = 2  # desktop sandboxes are heavy (stock template)
MAX_JOBS = 50  # in-memory job store cap; oldest finished jobs are evicted
LOG_TAIL_CHARS = 8000
LOG_KEEP_CHARS = 200_000  # per-job in-memory log bound
OPENROUTER_ANTHROPIC_BASE_URL = "https://openrouter.ai/api"
_PATH_PREFIX = 'export PATH="$HOME/.local/bin:$PATH"; '

# job_id -> job dict. Worker threads mutate jobs; _jobs_lock guards the store
# and each job's log buffer.
jobs = {}
_jobs_lock = threading.Lock()
_work_semaphore = asyncio.Semaphore(MAX_CONCURRENT_WORK)


class WorkRequest(BaseModel):
    task: str
    provider: str | None = None
    model: str | None = None


def _job_log(job, text):
    if not text:
        return
    with _jobs_lock:
        job["log"] += text.rstrip("\n") + "\n"
        if len(job["log"]) > LOG_KEEP_CHARS:
            job["log"] = "[log trimmed]\n" + job["log"][-LOG_KEEP_CHARS // 2:]
    _maybe_flush_job_log(job)


def _maybe_flush_job_log(job, force=False):
    """Mirror the formatted log into the sandbox so the desktop terminal
    tailing WORK_LOG_PATH shows live progress. Best effort, throttled."""
    desktop = job.get("_desktop")
    if desktop is None or job.get("_flush_disabled"):
        return
    now = time.monotonic()
    if not force and now - job.get("_last_flush", 0) < 3:
        return
    job["_last_flush"] = now
    try:
        with _jobs_lock:
            snapshot = job["log"]
        desktop.files.write(WORK_LOG_PATH, snapshot)
    except Exception:
        job["_flush_disabled"] = True


def _short(text, limit):
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[:limit] + "…"


def _tool_brief(block):
    name = block.get("name", "tool")
    inp = block.get("input") or {}
    if name == "Bash":
        brief = inp.get("command") or inp.get("description") or ""
    elif inp.get("file_path"):
        brief = inp["file_path"]
    elif inp.get("path"):
        brief = inp["path"]
    elif inp.get("pattern"):
        brief = inp["pattern"]
    else:
        brief = json.dumps(inp, default=str)
    return f"{name} {_short(brief, 200)}".rstrip()


def _result_content(block):
    content = block.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(
            b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text"
        )
    return ""


def _format_claude_line(job, line):
    """Format one stream-json NDJSON line into the job log; capture the
    final result event and the last assistant text as fallbacks."""
    line = line.strip()
    if not line:
        return
    try:
        event = json.loads(line)
    except json.JSONDecodeError:
        _job_log(job, line[:1000])
        return
    etype = event.get("type")
    if etype == "system" and event.get("subtype") == "init":
        _job_log(job, f"[claude] session started · model {event.get('model', '?')}")
    elif etype == "assistant":
        for block in (event.get("message") or {}).get("content") or []:
            if not isinstance(block, dict):
                continue
            if block.get("type") == "text" and block.get("text"):
                job["_last_text"] = block["text"]
                _job_log(job, block["text"])
            elif block.get("type") == "tool_use":
                _job_log(job, f"[tool] {_tool_brief(block)}")
    elif etype == "user":
        for block in (event.get("message") or {}).get("content") or []:
            if isinstance(block, dict) and block.get("type") == "tool_result" and block.get("is_error"):
                _job_log(job, f"[tool error] {_short(_result_content(block), 300)}")
    elif etype == "result":
        job["_result_event"] = event
        secs = (event.get("duration_ms") or 0) / 1000
        cost = event.get("total_cost_usd")
        cost_txt = f" · ${cost:.4f}" if isinstance(cost, (int, float)) else ""
        _job_log(job, f"[claude] finished · {secs:.0f}s{cost_txt} · subtype {event.get('subtype')}")


def _format_claude_stdout(job, chunk):
    """stdout arrives in arbitrary chunks; buffer and format whole lines."""
    job["_buf"] += chunk
    while "\n" in job["_buf"]:
        line, job["_buf"] = job["_buf"].split("\n", 1)
        _format_claude_line(job, line)


def _format_claude_stderr(job, chunk):
    job["_err_buf"] += chunk
    while "\n" in job["_err_buf"]:
        line, job["_err_buf"] = job["_err_buf"].split("\n", 1)
        if line.strip():
            _job_log(job, f"[stderr] {line[:500]}")


def _claude_env(provider, model):
    """Process env for the claude invocation. Keys come from the server env
    only and go straight into the sandbox process env — never logged.
    IS_SANDBOX=1 is Anthropic's documented escape hatch that lets
    --dangerously-skip-permissions run even if the sandbox user is root."""
    envs = {"IS_SANDBOX": "1"}
    if provider == "anthropic":
        envs["ANTHROPIC_API_KEY"] = os.environ["ANTHROPIC_API_KEY"]
    else:  # openrouter — exact assignments from OpenRouter's integration doc
        envs["ANTHROPIC_BASE_URL"] = OPENROUTER_ANTHROPIC_BASE_URL
        envs["ANTHROPIC_AUTH_TOKEN"] = os.environ["OPENROUTER_API_KEY"]
        envs["ANTHROPIC_API_KEY"] = ""  # explicitly blank, per the doc
        # Pin every model alias to the requested slug (or the server default)
        # so subagents/background tasks don't fall back to Claude aliases.
        slug = model or DEFAULT_MODEL
        for var in (
            "ANTHROPIC_MODEL",
            "ANTHROPIC_DEFAULT_OPUS_MODEL",
            "ANTHROPIC_DEFAULT_SONNET_MODEL",
            "ANTHROPIC_DEFAULT_HAIKU_MODEL",
            "CLAUDE_CODE_SUBAGENT_MODEL",
        ):
            envs[var] = slug
    return envs


def _run_check(desktop, cmd, timeout=60):
    """Run a command without raising; return (exit_code, stdout, stderr)."""
    try:
        result = desktop.commands.run(cmd, timeout=timeout)
        return result.exit_code, result.stdout or "", result.stderr or ""
    except Exception as exc:  # CommandExitException carries the output
        return (
            getattr(exc, "exit_code", 1),
            getattr(exc, "stdout", "") or "",
            getattr(exc, "stderr", "") or "",
        )


def _claude_available(desktop):
    code, _, _ = _run_check(desktop, _PATH_PREFIX + "command -v claude", timeout=60)
    return code == 0


def _install_claude(desktop, job):
    # Primary: Anthropic's native installer — a self-contained binary that
    # needs no Node.js (whether the stock desktop template ships Node/npm is
    # unverified, so the build must not depend on it).
    _run_check(desktop, "curl -fsSL https://claude.ai/install.sh | bash", timeout=WORK_INSTALL_TIMEOUT)
    if _claude_available(desktop):
        _job_log(job, "[work] Claude Code installed (native installer)")
        return
    # Fallback: the npm package, if the template happens to have Node.
    _job_log(job, "[work] native installer did not yield a claude binary; trying npm…")
    _, out, err = _run_check(
        desktop, "npm install -g @anthropic-ai/claude-code", timeout=WORK_INSTALL_TIMEOUT
    )
    if _claude_available(desktop):
        _job_log(job, "[work] Claude Code installed (npm)")
        return
    raise RuntimeError(
        "could not install Claude Code (native installer and npm both failed). "
        f"Last npm output: {(err or out)[-500:]}"
    )


def _open_log_terminal(desktop, job):
    """Open a terminal on the desktop tailing the job log. Best effort."""
    try:
        desktop.commands.run(f"touch {WORK_LOG_PATH}", timeout=30)
        desktop.commands.run(
            "nohup xfce4-terminal --title 'Claude Code — live log' "
            f"-e 'tail -f {WORK_LOG_PATH}' >/dev/null 2>&1 &",
            background=True,
            timeout=30,
        )
        _job_log(job, "[work] live log terminal opened on the desktop")
    except Exception as exc:
        _job_log(job, f"[work] (log terminal unavailable: {exc})")


def _run_work_job(job):
    """Worker body (runs in a thread): install Claude Code if needed, run the
    task, capture the formatted log, then close the sandbox."""
    desktop = job["_desktop"]
    step = "setup"
    try:
        job["status"] = "running"
        _job_log(
            job,
            f"[work] sandbox {job['sandbox_id']} · provider {job['provider']} · "
            f"model {job['effective_model'] or 'claude-code default'} · workdir {WORK_DIR}",
        )
        desktop.commands.run(f"mkdir -p {WORK_DIR}", timeout=60)

        step = "installing Claude Code"
        if not _claude_available(desktop):
            _job_log(job, "[work] Claude Code not found — installing…")
            _install_claude(desktop, job)
        _, version_out, _ = _run_check(desktop, _PATH_PREFIX + "claude --version", timeout=60)
        _job_log(job, f"[work] {version_out.strip() or 'claude --version unavailable'}")

        step = "opening log terminal"
        _open_log_terminal(desktop, job)

        step = "running Claude Code"
        cmd = (
            _PATH_PREFIX
            + "claude -p "
            + shlex.quote(job["task"])
            + " --output-format stream-json --verbose --dangerously-skip-permissions"
        )
        if job["provider"] == "anthropic" and job["model"]:
            # Anthropic mode pins the model with the CLI flag; OpenRouter mode
            # pins it through the ANTHROPIC_*_MODEL env vars instead (doc).
            cmd += " --model " + shlex.quote(job["model"])
        handle = desktop.commands.run(
            cmd,
            background=True,
            envs=_claude_env(job["provider"], job["model"]),
            cwd=WORK_DIR,
            timeout=WORK_COMMAND_TIMEOUT,
        )
        exit_code = 0
        wait_error = None
        try:
            result = handle.wait(
                on_stdout=lambda chunk: _format_claude_stdout(job, chunk),
                on_stderr=lambda chunk: _format_claude_stderr(job, chunk),
            )
            exit_code = result.exit_code
        except Exception as exc:  # CommandExitException on non-zero exit
            exit_code = getattr(exc, "exit_code", None)
            wait_error = str(exc)
        if job["_buf"].strip():
            _format_claude_line(job, job["_buf"])
            job["_buf"] = ""
        if job["_err_buf"].strip():
            _job_log(job, f"[stderr] {job['_err_buf'][:500]}")
            job["_err_buf"] = ""

        result_event = job.get("_result_event")
        if result_event is not None:
            result_text = result_event.get("result") or job.get("_last_text") or ""
            if result_event.get("is_error") or result_event.get("subtype") not in ("success", None):
                job["status"] = "error"
                job["error"] = f"Claude Code reported an error: {result_text[:500]}"
                _job_log(job, f"[work] error: {job['error']}")
            else:
                job["status"] = "done"
                job["result"] = result_text
        elif exit_code not in (0, None):
            job["status"] = "error"
            job["error"] = f"claude exited with code {exit_code}" + (
                f": {wait_error[:300]}" if wait_error else ""
            )
            _job_log(job, f"[work] error: {job['error']}")
        else:
            job["status"] = "done"
            job["result"] = job.get("_last_text") or ""
    except Exception as exc:
        job["status"] = "error"
        job["error"] = f"{step} failed: {exc}"
        _job_log(job, f"[work] error: {job['error']}")
    finally:
        job["finished_at"] = time.time()
        _maybe_flush_job_log(job, force=True)
        try:
            desktop.kill()
            _job_log(job, "[work] sandbox closed")
        except Exception:
            pass


def _create_desktop():
    from e2b_desktop import Sandbox

    return Sandbox.create(
        api_key=os.environ["E2B_API_KEY"],
        timeout=WORK_SANDBOX_TIMEOUT,
        resolution=(1280, 800),
        # The stream URL is loaded in a browser iframe, which cannot send
        # the e2b-traffic-access-token header — without this, E2B's proxy
        # answers 403 "Missing traffic access token". Public traffic keeps
        # the noVNC page reachable; the stream itself stays protected by
        # its per-sandbox VNC password (stream auth key in the URL).
        network={"allow_public_traffic": True},
    )


def _start_stream(desktop):
    desktop.stream.start(require_auth=True)
    auth_key = desktop.stream.get_auth_key()
    return desktop.stream.get_url(auth_key=auth_key)


def _register_job(job):
    with _jobs_lock:
        jobs[job["id"]] = job
        while len(jobs) > MAX_JOBS:
            finished = [j for j in jobs.values() if j["status"] in ("done", "error")]
            if not finished:
                break
            oldest = min(finished, key=lambda j: j["created_at"])
            del jobs[oldest["id"]]


async def _work_runner(job):
    try:
        await asyncio.to_thread(_run_work_job, job)
    except Exception as exc:  # _run_work_job handles its own errors; last resort
        job["status"] = "error"
        job["error"] = f"worker crashed: {exc}"
    finally:
        _work_semaphore.release()


@app.post("/api/work")
async def start_work(payload: WorkRequest, x_app_secret: str | None = Header(default=None)):
    check_app_secret(x_app_secret)
    provider = (payload.provider or "anthropic").lower()
    if provider not in ("anthropic", "openrouter"):
        raise HTTPException(status_code=400, detail=f"Unknown provider: {provider}")
    if not os.environ.get("E2B_API_KEY"):
        raise HTTPException(
            status_code=503, detail="e2b not configured: E2B_API_KEY is not set on the server"
        )
    if provider == "anthropic" and not anthropic_configured():
        raise HTTPException(
            status_code=503,
            detail="anthropic not configured: ANTHROPIC_API_KEY is not set on the server",
        )
    if provider == "openrouter" and not openrouter_configured():
        raise HTTPException(
            status_code=503,
            detail="openrouter not configured: OPENROUTER_API_KEY is not set on the server",
        )
    task = payload.task.strip()
    if not task:
        raise HTTPException(status_code=400, detail="task is empty")

    try:
        await asyncio.wait_for(_work_semaphore.acquire(), timeout=0.1)
    except asyncio.TimeoutError:
        raise HTTPException(
            status_code=429, detail=f"Too many work jobs running (max {MAX_CONCURRENT_WORK})"
        )

    job = {
        "id": str(uuid.uuid4()),
        "task": task,
        "provider": provider,
        "model": payload.model,
        "effective_model": payload.model or (DEFAULT_MODEL if provider == "openrouter" else None),
        "status": "starting",
        "sandbox_id": None,
        "stream_url": None,
        "log": "",
        "result": None,
        "error": None,
        "created_at": time.time(),
        "finished_at": None,
        "_desktop": None,
        "_buf": "",
        "_err_buf": "",
        "_last_text": "",
        "_result_event": None,
        "_last_flush": 0.0,
        "_flush_disabled": False,
        "_task": None,
    }
    try:
        desktop = await asyncio.to_thread(_create_desktop)
        job["_desktop"] = desktop
        job["sandbox_id"] = desktop.sandbox_id
        job["stream_url"] = await asyncio.to_thread(_start_stream, desktop)
    except Exception as exc:
        if job["_desktop"] is not None:
            try:
                job["_desktop"].kill()
            except Exception:
                pass
        _work_semaphore.release()
        raise HTTPException(status_code=502, detail=f"failed to start desktop sandbox: {exc}")

    _register_job(job)
    job["_task"] = asyncio.create_task(_work_runner(job))
    return {
        "job_id": job["id"],
        "sandbox_id": job["sandbox_id"],
        "stream_url": job["stream_url"],
        "status": "starting",
        "provider": job["provider"],
        "model": job["model"],
        "effective_model": job["effective_model"],
    }


@app.get("/api/work/{job_id}")
async def work_status(job_id: str, x_app_secret: str | None = Header(default=None)):
    check_app_secret(x_app_secret)
    with _jobs_lock:
        job = jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="unknown job_id")
        return {
            "job_id": job["id"],
            "status": job["status"],
            "provider": job["provider"],
            "model": job["model"],
            "effective_model": job["effective_model"],
            "sandbox_id": job["sandbox_id"],
            "stream_url": job["stream_url"],
            "log_tail": job["log"][-LOG_TAIL_CHARS:],
            "result": job["result"],
            "error": job["error"],
        }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "7860")))
