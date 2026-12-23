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
  POST /api/desktop/browser-check -> sandbox-computer-v3: live-proof the
                           desktop browser (status, open real page,
                           screenshot, profile persistence), then kill it.
  POST /api/image       -> Studio: generate ONE image via OpenRouter's Images
                           API; returns it as a data URL.
  POST /api/video       -> Studio: submit ONE video job to OpenRouter's
                           Videos API; returns the job id immediately.
  GET  /api/video/{id}  -> Studio: poll a video job; on completion returns
                           the signed playback URL and the reported cost.
  POST /api/session            -> v3: start a conversational session: a
                                  persistent Claude Code process on a desktop
                                  sandbox, driven by a file-bridged runner.
  POST /api/runtime-session    -> Agentic Runtime V1: start a v3 session
                                  bound to one Archetype runtime run. The
                                  sandbox carries the run's capability token
                                  (ARCHETYPE_RUN_TOKEN) + the app URL
                                  (ARCHETYPE_APP_URL) for the bridge CLI the
                                  server writes into the sandbox, and the
                                  runtime brief is delivered as the first
                                  message. The token is a scoped capability
                                  (one run, one organization, expiring) —
                                  never a provider key or sandbox credential.
  POST /api/session/{id}/message -> send one user turn (resumes if paused).
  POST /api/session/{id}/answer  -> answer a question Claude asked.
  POST /api/session/{id}/takeover -> record a human desktop takeover
                                  start/end as a stream event (Watch
                                  attribution; record + label only).
  POST /api/session/{id}/end     -> end the conversation, kill the sandbox.
  GET  /api/session/{id}?since=N -> poll status + new thread events.
  GET  /api/session/{id}/screenshot/{seq} -> one step screenshot's bytes
                                  (Build 4: the Watch panel's per-action
                                  evidence; the app uploads it to its own
                                  durable store and persists the URL).
  GET  /api/session/{id}/artifact/{key} -> one harvested session file's
                                  bytes (Artifacts Build A: files the agent
                                  wrote during a turn, harvested at
                                  turn_done; the app uploads them to its
                                  durable store and registers a record).

v3 pause rule (product requirement): the desktop PAUSES whenever the agent
is waiting — on the user, on an answer, or idle past a short grace period —
and only runs while actively working. Paused sandboxes cost $0 and resume
with their memory (and the Claude session) intact; a session paused for 2h
is ended automatically.

Keys (E2B_API_KEY, OPENROUTER_API_KEY, ANTHROPIC_API_KEY) and the optional
APP_SECRET come from the environment / hosting platform secrets only. Never
hardcoded, never logged, never returned to clients.
"""
import asyncio
import ipaddress
import json
import mimetypes
import os
import posixpath
import re
import shlex
import threading
import time
import uuid

import httpx
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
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
# E2B desktop rate card for the stock desktop size used by work/session
# sandboxes. The app duplicates these constants in src/lib/usage-finance.js;
# keep both places in sync. Paused time is excluded by session active-time
# tracking below.
E2B_DESKTOP_VCPUS = 8
E2B_DESKTOP_RAM_GIB = 8
E2B_VCPU_USD_PER_SECOND = 0.000014
E2B_RAM_USD_PER_GIB_SECOND = 0.0000045
E2B_DESKTOP_USD_PER_ACTIVE_SECOND = (
    E2B_DESKTOP_VCPUS * E2B_VCPU_USD_PER_SECOND
    + E2B_DESKTOP_RAM_GIB * E2B_RAM_USD_PER_GIB_SECOND
)
E2B_DESKTOP_USD_PER_ACTIVE_HOUR = E2B_DESKTOP_USD_PER_ACTIVE_SECOND * 3600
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



# --- Session browser policy (HIGH-1, 2026-12-15) ---------------------------
# QA finding: the approval gates guarded a named tool that no longer
# exists, while the live bridge-session CLI browsing (web-open/web-act
# in archetype-computer.py) was ungated — a seat could click/type on
# any public host, including sign-in pages. The fix is CLI-side
# enforcement driven by a per-session policy the APP supplies at
# session-create time (APP_SECRET-gated, like every endpoint here):
#
#   browser_policy: {act_hosts: [...], sign_in_hosts: [...]}
#
# Reading (web-open, web-act text) stays open on any public https
# host. Acting (web-act click/type) requires the host to match
# act_hosts (exact host, or *.suffix matching subdomains only).
# Typing on a sign_in_hosts host is always denied
# (SIGN_IN_HUMAN_ONLY) — credentials are human-only, takeover.
# No policy supplied = act denied everywhere (safe default).
#
# Injection: the server writes the normalized policy to
# BROWSER_POLICY_PATH inside the sandbox (chmod 444) BEFORE the
# runner/agent starts, and the CLI reads that file on every
# web-act. There is deliberately NO environment-variable channel:
# the agent invokes the CLI from its own shell, so an env policy
# would be agent-settable per invocation. Honest residual: the
# agent has a shell in its own sandbox as the same user, so a
# determined agent could chmod/rewrite the policy file, edit the
# CLI, or drive Chrome directly. This is enforcement on the
# sanctioned tool path (the seat's normal hands), not a sandbox
# escape proof; the harness prompt forbids working around a
# denial, and denials land in the browser audit event.
BROWSER_POLICY_PATH = "/home/user/.archetype-browser-policy.json"
_BROWSER_POLICY_MAX_HOSTS = 64
_POLICY_BLOCKED_SUFFIXES = (
    ".local", ".internal", ".intranet", ".corp", ".lan", ".home",
    ".home.arpa",
)


class BrowserPolicyIn(BaseModel):
    act_hosts: list[str] = []
    sign_in_hosts: list[str] = []


def _ip_is_public(ip):
    # is_global alone admits multicast; exclude it and reserved.
    return ip.is_global and not ip.is_multicast and not ip.is_reserved


def _normalize_policy_host(entry):
    """One policy entry -> normalized host pattern or None.
    Exact public host, public IP literal, or *.suffix (subdomains
    only). Schemes, ports, paths, credentials, bare wildcards,
    local/private/numeric-form hosts are all invalid."""
    if not isinstance(entry, str):
        return None
    host = entry.strip().lower().rstrip(".")
    if not host or len(host) > 253 or any(
            ch in host for ch in " /\\@:?#[]_\t\r\n"):
        return None
    wildcard = host.startswith("*.")
    if wildcard:
        host = host[2:]
    elif "*" in host:
        return None
    if host == "localhost" or host.endswith(_POLICY_BLOCKED_SUFFIXES):
        return None
    labels = host.split(".")
    if all(re.fullmatch(r"0x[0-9a-f]+|[0-9]+", label) for label in labels):
        # IP form: only a canonical dotted-quad public address.
        if wildcard or len(labels) != 4 or not all(
                re.fullmatch(r"0|[1-9][0-9]{0,2}", label)
                and int(label) <= 255 for label in labels):
            return None
        try:
            if not _ip_is_public(ipaddress.ip_address(host)):
                return None
        except ValueError:
            return None
        return host
    if len(labels) < 2 or not re.fullmatch(r"[a-z]{2,}", labels[-1]):
        return None
    if not all(re.fullmatch(r"[a-z0-9]([a-z0-9-]*[a-z0-9])?", label)
               for label in labels):
        return None
    return ("*." + host) if wildcard else host


def _normalize_browser_policy(raw):
    """browser_policy payload -> {act_hosts, sign_in_hosts} with
    normalized, deduped entries. None = safe default (act denied
    everywhere). Raises ValueError with a plain-words detail on an
    invalid entry — a bad policy must fail the create call, never
    silently widen or narrow."""
    if raw is None:
        return {"act_hosts": [], "sign_in_hosts": []}
    if isinstance(raw, BrowserPolicyIn):
        raw = {"act_hosts": raw.act_hosts, "sign_in_hosts": raw.sign_in_hosts}
    if not isinstance(raw, dict):
        raise ValueError("browser_policy must be an object with "
                         "act_hosts and sign_in_hosts lists")
    out = {}
    for key in ("act_hosts", "sign_in_hosts"):
        entries = raw.get(key) or []
        if not isinstance(entries, list):
            raise ValueError(f"browser_policy.{key} must be a list of hosts")
        if len(entries) > _BROWSER_POLICY_MAX_HOSTS:
            raise ValueError(
                f"browser_policy.{key} is capped at "
                f"{_BROWSER_POLICY_MAX_HOSTS} hosts")
        normalized = []
        for entry in entries:
            host = _normalize_policy_host(entry)
            if host is None:
                raise ValueError(
                    f"browser_policy.{key} entry is not a valid public "
                    f"host or *.suffix pattern: {str(entry)[:80]!r}")
            if host not in normalized:
                normalized.append(host)
        out[key] = normalized
    return out


def _browser_policy_or_400(raw):
    try:
        return _normalize_browser_policy(raw)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


def _write_browser_policy(desktop, policy):
    """Write the session's browser policy into the sandbox before
    the agent starts; the CLI reads it on every web-act. chmod 444
    so the sanctioned path cannot rewrite it casually (residual
    same-user shell tamper is labeled at BROWSER_POLICY_PATH)."""
    _run_check(
        desktop,
        "chmod 644 " + shlex.quote(BROWSER_POLICY_PATH) + " 2>/dev/null; true",
        timeout=30,
    )
    desktop.files.write(
        BROWSER_POLICY_PATH,
        json.dumps({"version": 1, **_normalize_browser_policy(policy)}),
    )
    _run_check(desktop, "chmod 444 " + shlex.quote(BROWSER_POLICY_PATH),
               timeout=30)

class ChatRequest(BaseModel):
    message: str
    session_id: str | None = None
    model: str | None = None


# ------------------------------------------------------------ session cost meter
# Claude Code's stream-json total_cost_usd is priced on Claude
# Code's own internal rate card, NOT on the rates of the model a
# session was actually routed to. For a session running on a
# cheap routed model (Muse Ember via OpenRouter) that figure
# overstates the provider bill by ~100-300x (observed 2026-12-04:
# the app meter read $9.1061 for a session OpenRouter billed at
# roughly $0.03). The result event also carries per-model token
# usage (modelUsage), so the meter recomputes the cost from the
# routed models' real per-token rates whenever every model in
# the usage is in the table below. Rates are USD per million
# tokens, from the provider's published pricing (verified
# against OpenRouter, 2026-12-04). Cache reads price at 10% of
# the input rate and cache creation at 125% — the standard
# ratios, and the ones the observed per-turn bills match.
# A model outside the table falls back to Claude Code's figure:
# an overstated number for a known model is worse than the
# fallback only when we KNOW the right rates; otherwise the
# fallback is the honest available figure, and the app labels
# the meter an estimate either way.
MODEL_RATES_USD_PER_MTOK = {
    "muse-ember": {"input": 0.10, "output": 0.50},
    "muse-spark": {"input": 1.25, "output": 4.25},
    "muse-wonder": {"input": 4.00, "output": 20.00},
}
CACHE_READ_INPUT_FRACTION = 0.10
CACHE_CREATION_INPUT_FRACTION = 1.25


def _rates_for_model(model_id):
    """The rate card for a model id, matched by family substring
    (ids arrive as 'meta/muse-ember', 'muse-ember', or a dated
    variant); None when the model is not in the table."""
    if not isinstance(model_id, str):
        return None
    lowered = model_id.lower()
    for family, rates in MODEL_RATES_USD_PER_MTOK.items():
        if family in lowered:
            return rates
    return None


def _usage_tokens(usage, *names):
    for name in names:
        value = usage.get(name)
        if isinstance(value, (int, float)):
            return float(value)
    return 0.0


def model_usage_cost_usd(model_usage):
    """Cumulative USD cost of a Claude Code modelUsage map
    (model id -> cumulative token usage) at the table's rates.
    Returns None when the map is missing/empty or any model in
    it has no rate card — a partial recompute would understate,
    which is the one direction this meter must never err in."""
    if not isinstance(model_usage, dict) or not model_usage:
        return None
    total = 0.0
    for model_id, usage in model_usage.items():
        if not isinstance(usage, dict):
            return None
        rates = _rates_for_model(model_id)
        if rates is None:
            return None
        input_tokens = _usage_tokens(usage, "inputTokens", "input_tokens")
        output_tokens = _usage_tokens(usage, "outputTokens", "output_tokens")
        cache_read = _usage_tokens(usage, "cacheReadInputTokens", "cache_read_input_tokens")
        cache_creation = _usage_tokens(usage, "cacheCreationInputTokens", "cache_creation_input_tokens")
        total += (
            input_tokens * rates["input"]
            + output_tokens * rates["output"]
            + cache_read * rates["input"] * CACHE_READ_INPUT_FRACTION
            + cache_creation * rates["input"] * CACHE_CREATION_INPUT_FRACTION
        ) / 1_000_000
    return total


def reported_cost(event):
    """(cost_usd, basis) for a result / turn_done event: the
    usage-recomputed cost ('model_rates') when computable, else
    Claude Code's own total ('claude_code'), else (None, None)."""
    if not isinstance(event, dict):
        return None, None
    usage_cost = model_usage_cost_usd(event.get("model_usage") or event.get("modelUsage"))
    if usage_cost is not None:
        return usage_cost, "model_rates"
    raw = event.get("cost_usd")
    if not isinstance(raw, (int, float)):
        raw = event.get("total_cost_usd")
    if isinstance(raw, (int, float)):
        return float(raw), "claude_code"
    return None, None


def _accumulate_chat_usage(totals, usage):
    """Add one OpenRouter usage object to a chat response accumulator.

    Only fields the provider actually reports are retained. A missing cost
    stays missing; the app records that event as unpriced rather than
    estimating a model price.
    """
    if not isinstance(usage, dict):
        return
    for source, target in (("prompt_tokens", "input_tokens"), ("completion_tokens", "output_tokens")):
        value = usage.get(source)
        if isinstance(value, (int, float)):
            totals[target] = totals.get(target, 0) + value
    cost = usage.get("cost")
    if isinstance(cost, (int, float)):
        totals["cost_usd"] = totals.get("cost_usd", 0.0) + float(cost)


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
        body = resp.json()
        usage = body.get("usage") if isinstance(body, dict) else None
        return body["choices"][0]["message"], usage if isinstance(usage, dict) else {}


def anthropic_configured():
    return bool(os.environ.get("ANTHROPIC_API_KEY"))


def openrouter_configured():
    return bool(os.environ.get("OPENROUTER_API_KEY"))


# Key preflight (2026-12-13): the Render OPENROUTER_API_KEY turned out
# to be an expired key — every session burned ~5 minutes in Claude
# Code's 10-attempt retry loop before failing 401, and /health still
# said "configured". Presence is not validity. Before a session/work
# job starts on OpenRouter, verify the key against /auth/key (cached
# 60s); a definitively dead key falls back to Anthropic when available
# (narrated, never silent) or fails fast with the real reason. A
# network failure to verify proves nothing — proceed as before.
_OPENROUTER_KEY_CACHE = {"at": 0.0, "status": None, "detail": ""}


def _openrouter_key_status():
    """(valid, detail): valid True/False when OpenRouter answered,
    None when verification itself failed."""
    now = time.time()
    if now - _OPENROUTER_KEY_CACHE["at"] < 60:
        return _OPENROUTER_KEY_CACHE["status"], _OPENROUTER_KEY_CACHE["detail"]
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        return False, "OPENROUTER_API_KEY is not set on the server"
    try:
        resp = httpx.get(
            "https://openrouter.ai/api/v1/auth/key",
            headers={"Authorization": f"Bearer {key}"},
            timeout=8,
        )
    except Exception:
        return None, "could not verify the OpenRouter key"
    if resp.status_code in (401, 403):
        status, detail = False, f"OpenRouter key rejected (HTTP {resp.status_code}) — expired or revoked"
    elif resp.status_code == 200:
        status, detail = True, ""
        try:
            data = resp.json().get("data") or {}
            remaining = data.get("limit_remaining")
            if isinstance(remaining, (int, float)) and remaining <= 0:
                status, detail = False, "OpenRouter key has no credit remaining on its limit"
        except Exception:
            pass
    else:
        return None, f"OpenRouter key check returned HTTP {resp.status_code}"
    _OPENROUTER_KEY_CACHE.update({"at": now, "status": status, "detail": detail})
    return status, detail


def _resolve_provider(provider, model):
    """Route around a dead OpenRouter key before any sandbox spins.
    Returns (provider, model, notice). Raises 503 only when the chosen
    provider is definitively unusable and no fallback exists."""
    if provider != "openrouter":
        return provider, model, None
    valid, detail = _openrouter_key_status()
    if valid is not False:
        return provider, model, None
    if anthropic_configured():
        notice = (
            f"{detail}. Fell back to the Anthropic provider for this run — "
            "replace OPENROUTER_API_KEY on the agent server to restore the configured model."
        )
        print(f"[provider] {notice}", flush=True)
        return "anthropic", None, notice
    raise HTTPException(status_code=503, detail=detail)


@app.get("/health")
async def health():
    key_valid, key_detail = (None, "")
    if openrouter_configured():
        key_valid, key_detail = await asyncio.to_thread(_openrouter_key_status)
    return {
        "ok": True,
        "keys_configured": keys_configured(),
        "anthropic_configured": anthropic_configured(),
        "openrouter_configured": openrouter_configured(),
        "openrouter_key_valid": key_valid,
        "openrouter_key_detail": key_detail or None,
        "durability": "e2b-registry-v1+reattach",
        "recovered_sessions": _recovered_sessions["count"],
        "recovery_error": _recovered_sessions["error"],
    }


@app.on_event("startup")
async def _startup_recover_sessions():
    asyncio.create_task(_recover_sessions())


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
        usage_totals = {}

        for _step in range(MAX_STEPS):
            message, usage = await call_model(model, session["messages"])
            _accumulate_chat_usage(usage_totals, usage)
            session["messages"].append(message)
            tool_calls = message.get("tool_calls") or []
            if not tool_calls:
                return {
                    "reply": message.get("content") or "",
                    "session_id": session_id,
                    "model": model,
                    "trail": trail,
                    "usage": usage_totals,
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
            "usage": usage_totals,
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
    browser_policy: BrowserPolicyIn | None = None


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
    elif etype == "system" and event.get("subtype") == "api_retry":
        _job_log(
            job,
            f"[claude] model provider retry {event.get('attempt', '?')}"
            f"/{event.get('max_retries', '?')}"
            + (f" · HTTP {event['error_status']}" if event.get("error_status") else ""),
        )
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
        try:
            desktop.files.write(COMPUTER_CLI_PATH, COMPUTER_CLI_PY)
            # HIGH-1: same browser policy as sessions. If this write
            # fails the CLI default still denies act (fail closed).
            _write_browser_policy(desktop, job.get("_browser_policy"))
        except Exception:
            pass  # GUI hands are best-effort in work mode; the task still runs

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
            + " --append-system-prompt "
            + shlex.quote(ARCHETYPE_HARNESS_PROMPT)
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


def _create_desktop(metadata=None):
    from e2b_desktop import Sandbox

    kwargs = {}
    if metadata:
        # Durability (2026-12-14): E2B itself is the session registry.
        # Tagged sandboxes are listable after any server restart, so a
        # deploy/crash reattaches instead of orphaning live work.
        kwargs["metadata"] = {str(k): str(v) for k, v in metadata.items() if v is not None}
    return Sandbox.create(
        api_key=os.environ["E2B_API_KEY"],
        timeout=WORK_SANDBOX_TIMEOUT,
        resolution=(1280, 800),
        **kwargs,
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
    provider, model, provider_notice = await asyncio.to_thread(
        _resolve_provider, provider, payload.model
    )
    task = payload.task.strip()
    if not task:
        raise HTTPException(status_code=400, detail="task is empty")
    browser_policy = _browser_policy_or_400(payload.browser_policy)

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
        "model": model,
        "provider_notice": provider_notice,
        "effective_model": model or (DEFAULT_MODEL if provider == "openrouter" else None),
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
        "_browser_policy": browser_policy,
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
        "browser_policy": job["_browser_policy"],
    }


@app.get("/api/work/{job_id}")
async def work_status(job_id: str, x_app_secret: str | None = Header(default=None)):
    check_app_secret(x_app_secret)
    with _jobs_lock:
        job = jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="unknown job_id")
        result_event = job.get("_result_event") or {}
        # Same repricing as the session meter (reported_cost):
        # Claude Code's total is priced on its own rate card.
        cost, cost_basis = reported_cost(result_event)
        end = job.get("finished_at") or time.time()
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
            "cost_usd": cost,
            "cost_basis": cost_basis,
            "active_seconds": max(0.0, end - job["created_at"]),
        }


# ------------------------------------------------------------ studio images
# POST /api/image generates ONE image through OpenRouter's Images API
# (POST /api/v1/images) with the server's OPENROUTER_API_KEY and returns it
# as a data URL. The key goes only to OpenRouter — never logged, never
# returned. The base64 payload is never logged either (it is megabytes).

OPENROUTER_IMAGES_URL = "https://openrouter.ai/api/v1/images"
DEFAULT_IMAGE_MODEL = "google/gemini-2.5-flash-image"
IMAGE_TIMEOUT = 240  # seconds; image generation can take a while
IMAGE_ERROR_CHARS = 300


class ImageRequest(BaseModel):
    prompt: str
    model: str | None = None
    aspect_ratio: str | None = None
    size: str | None = None


def _provider_error_message(resp):
    """Best-effort short message from an OpenRouter error body."""
    try:
        body = resp.json()
    except Exception:
        body = None
    message = None
    if isinstance(body, dict):
        error = body.get("error")
        if isinstance(error, dict):
            message = error.get("message")
        elif isinstance(error, str):
            message = error
        if not message:
            message = body.get("message") or body.get("detail")
    if not message:
        message = (resp.text or "").strip()
    return _short(message or f"HTTP {resp.status_code}", IMAGE_ERROR_CHARS)



# --- sandbox-computer-v3 live browser check (2026-12-15) -------------------
# Desmond: "letsfixitnowthen" — prove on a REAL desktop which browser the
# stock template ships, that Chromium opens a real page, screenshot it,
# and verify the persistent profile. Secret-gated like every endpoint;
# spins one desktop, kills it in finally, reports elapsed seconds so the
# session cost is receipts, not vibes.
class BrowserCheckRequest(BaseModel):
    url: str = "https://example.com"
    organization_id: str | None = None
    mode: str = "desktop"  # desktop | headless (v4: agent browsing)
    # Leg 2 test surface (battery 2026-12-15): interaction + profile
    # persistence must be live-testable, not just open+text. verb is
    # click|type|text|profile-state (headless mode); selector is
    # required for click/type/text; text is the typed value for
    # verb=type — it is passed to the sandbox CLI only, never
    # logged, audited, or echoed in the response.
    verb: str | None = None
    selector: str | None = None
    text: str | None = None
    # HIGH-1: explicit policy for the check desktop. When omitted
    # and verb is click/type, the secret-gated caller has explicitly
    # authorized acting on this one URL, so the server synthesizes
    # act_hosts=[url host] for the throwaway check desktop only.
    # When supplied, it is respected exactly (it may deny).
    browser_policy: BrowserPolicyIn | None = None


_BROWSER_CHECK_VERBS = ("click", "type", "text", "profile-state")


def _browser_check_url_error(url):
    """URL guard for the browser-check endpoint. A guard rejection
    is a client error (400), never a 502 upstream failure (battery
    2026-12-15: private-IP rejection surfaced as 502 through the
    app route, and *.local slipped past the old regex into the
    sandbox path). Returns a detail string or None."""
    if not isinstance(url, str) or not url or len(url) > 2000:
        return "url must be a public https URL"
    if any(ord(ch) < 33 or ord(ch) == 127 for ch in url):
        return "url must be a public https URL"
    match = re.match(r"^https://([^/@:?#]+)(?::\d+)?(?:/\S*)?$", url)
    if not match:
        return "url must be a public https URL"
    host = match.group(1).lower().rstrip(".")
    if (host == "localhost" or host.endswith(_POLICY_BLOCKED_SUFFIXES)
            or "." not in host or "_" in host):
        return "url must be a public https URL"
    parts = host.split(".")
    if all(re.fullmatch(r"0x[0-9a-f]+|[0-9]+", part) for part in parts):
        # IP form (HIGH-1): decimal/octal/hex encodings such as
        # 2130706433, 0x7f000001, 0177.0.0.1, 127.1 are blocked;
        # only a canonical dotted-quad globally-routable address
        # (is_global excludes private, loopback, CGNAT 100.64/10,
        # link-local, multicast, reserved, documentation ranges)
        # passes.
        if len(parts) != 4 or not all(
                re.fullmatch(r"0|[1-9][0-9]{0,2}", part)
                and int(part) <= 255 for part in parts):
            return "url must be a public https URL"
        try:
            if not _ip_is_public(ipaddress.ip_address(host)):
                return "url must be a public https URL"
        except ValueError:
            return "url must be a public https URL"
        return None  # public IP literal
    if not re.match(r"^[a-z0-9]([a-z0-9.-]*[a-z0-9])?\.[a-z]{2,}$", host):
        return "url must be a public https URL"
    return None


def _browser_check_verb_error(payload):
    """Validate verb/selector/text params. Returns detail or None.
    The typed text value is never included in any message."""
    verb = (payload.verb or "").strip().lower() or None
    if verb is None:
        return None
    if verb not in _BROWSER_CHECK_VERBS:
        return "verb must be click, type, text, or profile-state"
    if (payload.mode or "desktop") != "headless":
        return "verb requires mode=headless"
    selector = (payload.selector or "").strip()
    if verb in ("click", "type", "text"):
        if not selector:
            return "selector is required for verb=" + verb
        if len(selector) > 500 or any(ord(ch) < 32 for ch in selector):
            return "selector is invalid"
    if verb == "type":
        if not payload.text:
            return "text is required for verb=type"
        if len(payload.text) > 2000:
            return "text is too long"
    return None


def _cli_json(desktop, args, timeout=90):
    code, out, err = _run_check(
        desktop,
        "python3 " + shlex.quote(COMPUTER_CLI_PATH) + " " + args,
        timeout=timeout,
    )
    parsed = None
    for line in reversed((out or "").strip().splitlines()):
        try:
            parsed = json.loads(line)
            break
        except Exception:
            continue
    return {"exit_code": code, "result": parsed,
            "stderr_tail": (err or "")[-500:]}


def _browser_check(url, organization_id=None, mode="desktop",
                   verb=None, selector=None, text=None,
                   browser_policy=None):
    import base64 as _b64

    started = time.time()
    desktop = _create_desktop(metadata={
        "purpose": "browser-check",
        "organization_id": organization_id or "lab",
    })
    try:
        sandbox_id = getattr(desktop, "sandbox_id", None)
        _run_check(desktop, f"mkdir -p {WORK_DIR}", timeout=60)
        desktop.files.write(COMPUTER_CLI_PATH, COMPUTER_CLI_PY)
        # HIGH-1 policy for the throwaway check desktop (see
        # BrowserCheckRequest.browser_policy): supplied policy is
        # respected exactly; otherwise an explicit secret-gated
        # click/type verb authorizes this one host, and everything
        # else gets the safe default (act denied).
        if browser_policy is not None:
            policy = _normalize_browser_policy(browser_policy)
        elif (verb or "").strip().lower() in ("click", "type"):
            host = _host_from_url(url)
            policy = {"act_hosts": [host] if host else [],
                      "sign_in_hosts": []}
        else:
            policy = {"act_hosts": [], "sign_in_hosts": []}
        _write_browser_policy(desktop, policy)
        status_before = _cli_json(desktop, "browser-status")
        if mode == "headless":
            # sandbox-computer-v4 proof: headless Chromium tool opens the
            # real page, verifies load, screenshots for Watch; then a
            # web-act on the same persistent profile. Default act is
            # text h1 (informational); an explicit verb
            # (click|type|text|profile-state, Leg 2 test surface) is
            # part of the verdict — its failure flips ok false. Typed
            # text goes to the sandbox CLI via shlex-quoted argv only;
            # it is never logged or echoed here.
            opened = _cli_json(desktop, "web-open " + shlex.quote(url), timeout=120)
            verb = (verb or "").strip().lower() or None
            acted = None
            if verb in ("click", "type", "text"):
                act_args = "web-act " + shlex.quote(url) + " " + verb + " " + shlex.quote(selector or "")
                if verb == "type":
                    act_args += " " + shlex.quote(text or "")
                acted = _cli_json(desktop, act_args, timeout=120)
            elif verb is None:
                acted = _cli_json(
                    desktop, "web-act " + shlex.quote(url) + " text h1", timeout=120)
            shot_path = ((acted or {}).get("result") or {}).get("screenshot") or \
                (opened.get("result") or {}).get("screenshot")
            screenshot_b64 = None
            if shot_path:
                try:
                    raw = desktop.files.read(shot_path, format="bytes")
                    if isinstance(raw, (bytes, bytearray)) and 0 < len(raw) <= 4_000_000:
                        screenshot_b64 = _b64.b64encode(bytes(raw)).decode()
                except Exception:
                    screenshot_b64 = None
            # Profile state: existence only (dir, Local State, cookies
            # file) — never profile contents. Two headless launches
            # above (open + act) shared this profile, so presence
            # after both is the persistence evidence available in one
            # check desktop.
            _, profile_ls, _ = _run_check(
                desktop,
                'P="$HOME/.archetype-browser-profile-headless"; '
                'test -d "$P" && echo HEADLESS_PROFILE_PRESENT; '
                'test -f "$P/Local State" && echo LOCAL_STATE_PRESENT; '
                'test -f "$P/Default/Cookies" && echo COOKIES_PRESENT; '
                'ls "$P" 2>/dev/null | head -10',
                timeout=60)
            profile_state = {
                "profile_present": "HEADLESS_PROFILE_PRESENT" in (profile_ls or ""),
                "local_state_present": "LOCAL_STATE_PRESENT" in (profile_ls or ""),
                "cookies_present": "COOKIES_PRESENT" in (profile_ls or ""),
            }
            open_ok = bool((opened.get("result") or {}).get("ok"))
            if verb in ("click", "type", "text"):
                ok = open_ok and bool((acted.get("result") or {}).get("ok"))
            elif verb == "profile-state":
                ok = open_ok and profile_state["profile_present"]
            else:
                ok = open_ok
            return {
                "ok": ok,
                "mode": "headless",
                "verb": verb,
                "sandbox_id": sandbox_id,
                "url": url,
                "elapsed_seconds": round(time.time() - started, 1),
                "browser_status_before": status_before,
                "web_open": opened,
                "web_act": acted,
                "web_act_text": acted if verb is None else None,
                "screenshot_png_base64": screenshot_b64,
                "profile_state": profile_state,
                "profile_listing": (profile_ls or "")[-1000:],
                "headless_profile_present": profile_state["profile_present"],
            }
        opened = _cli_json(desktop, "open-url " + shlex.quote(url), timeout=60)
        time.sleep(5)
        windows = _cli_json(desktop, "windows", timeout=60)
        shot = _cli_json(desktop, "screenshot browser-check.png", timeout=60)
        screenshot_b64 = None
        shot_path = ((shot.get("result") or {}).get("path")
                     or (WORK_DIR + "/browser-check.png"))
        try:
            raw = desktop.files.read(shot_path, format="bytes")
            if isinstance(raw, (bytes, bytearray)) and 0 < len(raw) <= 4_000_000:
                screenshot_b64 = _b64.b64encode(bytes(raw)).decode()
        except Exception:
            screenshot_b64 = None
        # Persistence: profile dir + Chrome "Local State" must exist after
        # first launch, and a second open-url must hand off to the running
        # instance (same profile) instead of dying or spawning Firefox.
        _, profile_ls, _ = _run_check(
            desktop,
            'ls -a "$HOME/.archetype-browser-profile" 2>/dev/null | head -20; '
            'test -f "$HOME/.archetype-browser-profile/Local State" '
            '&& echo LOCAL_STATE_PRESENT',
            timeout=60,
        )
        reopened = _cli_json(desktop, "open-url " + shlex.quote(url), timeout=60)
        status_after = _cli_json(desktop, "browser-status")
        return {
            # No false success: ok only when the page opened in a
            # verified-alive browser AND screenshot evidence exists.
            "ok": bool((opened.get("result") or {}).get("ok")) and bool(screenshot_b64),
            "sandbox_id": sandbox_id,
            "url": url,
            "elapsed_seconds": round(time.time() - started, 1),
            "browser_status_before": status_before,
            "open_url": opened,
            "windows": windows,
            "screenshot": {k: v for k, v in shot.items() if k != "result"},
            "screenshot_result": shot.get("result"),
            "screenshot_png_base64": screenshot_b64,
            "profile_listing": (profile_ls or "")[-1000:],
            "local_state_present": "LOCAL_STATE_PRESENT" in (profile_ls or ""),
            "reopen_url": reopened,
            "browser_status_after": status_after,
        }
    finally:
        try:
            desktop.kill()
        except Exception:
            pass


@app.post("/api/desktop/browser-check")
async def desktop_browser_check(payload: BrowserCheckRequest,
                                x_app_secret: str | None = Header(default=None)):
    check_app_secret(x_app_secret)
    if not os.environ.get("E2B_API_KEY"):
        raise HTTPException(
            status_code=503,
            detail="e2b not configured: E2B_API_KEY is not set on the server",
        )
    url = (payload.url or "https://example.com").strip()
    # Guard rejections are 400 (client error), never 502.
    url_error = _browser_check_url_error(url)
    if url_error:
        raise HTTPException(status_code=400, detail=url_error)
    verb_error = _browser_check_verb_error(payload)
    if verb_error:
        raise HTTPException(status_code=400, detail=verb_error)
    try:
        return await asyncio.wait_for(
            asyncio.to_thread(
                _browser_check, url, payload.organization_id,
                payload.mode if payload.mode in ("desktop", "headless") else "desktop",
                payload.verb, payload.selector, payload.text,
                _browser_policy_or_400(payload.browser_policy)
                if payload.browser_policy is not None else None),
            timeout=300,
        )
    except asyncio.TimeoutError:
        raise HTTPException(status_code=504,
                            detail="browser check timed out after 300s")
    except Exception as exc:
        raise HTTPException(status_code=502,
                            detail=f"browser check failed: {exc}"[:500])


@app.post("/api/image")
async def generate_image(payload: ImageRequest, x_app_secret: str | None = Header(default=None)):
    check_app_secret(x_app_secret)
    if not openrouter_configured():
        raise HTTPException(
            status_code=503,
            detail="openrouter not configured: OPENROUTER_API_KEY is not set on the server",
        )
    prompt = payload.prompt.strip()
    if not prompt:
        raise HTTPException(status_code=400, detail="prompt is empty")

    # Forward only the optional params the caller actually provided. The
    # Images API names the size tier "resolution" (512 / 1K / 2K / 4K).
    upstream = {"model": payload.model or DEFAULT_IMAGE_MODEL, "prompt": prompt}
    if payload.aspect_ratio:
        upstream["aspect_ratio"] = payload.aspect_ratio
    if payload.size:
        upstream["resolution"] = payload.size

    try:
        async with httpx.AsyncClient(timeout=IMAGE_TIMEOUT) as client:
            resp = await client.post(
                OPENROUTER_IMAGES_URL,
                headers={
                    "Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}",
                    "Content-Type": "application/json",
                },
                json=upstream,
            )
    except Exception as exc:
        # Transport failures are httpx.HTTPError, but client construction can
        # also raise httpx.InvalidURL (not an HTTPError subclass) in odd
        # proxy environments — either way the caller gets a clean 502.
        return JSONResponse(
            status_code=502,
            content={"ok": False, "error": f"could not reach OpenRouter: {_short(exc, IMAGE_ERROR_CHARS)}"},
        )

    if resp.status_code >= 400:
        return JSONResponse(
            status_code=resp.status_code,
            content={"ok": False, "error": _provider_error_message(resp)},
        )

    try:
        body = resp.json()
    except Exception:
        body = None
    items = body.get("data") if isinstance(body, dict) else None
    item = items[0] if isinstance(items, list) and items else None
    if not isinstance(item, dict):
        return JSONResponse(
            status_code=502,
            content={"ok": False, "error": "OpenRouter returned no image data"},
        )

    result = {"ok": True, "model": upstream["model"]}
    usage = body.get("usage") if isinstance(body, dict) else None
    if isinstance(usage, dict) and isinstance(usage.get("cost"), (int, float)):
        result["cost"] = usage["cost"]
    b64 = item.get("b64_json")
    if isinstance(b64, str) and b64:
        mime = item.get("mime_type") or item.get("media_type") or "image/png"
        result["image_data_url"] = f"data:{mime};base64,{b64}"
        return result
    url = item.get("url")
    if isinstance(url, str) and url:
        # Some providers return a hosted URL instead of base64; pass it
        # through in its own field rather than pretending it is a data URL.
        result["image_url"] = url
        return result
    return JSONResponse(
        status_code=502,
        content={"ok": False, "error": "OpenRouter returned an image item with no data"},
    )


# ------------------------------------------------------------ studio videos
# POST /api/video submits ONE video generation job to OpenRouter's Videos
# API (POST /api/v1/videos) with the server's OPENROUTER_API_KEY and returns
# the job id immediately — video generation is asynchronous (typically 30
# seconds to several minutes). GET /api/video/{job_id} polls the job and
# normalizes its status.
#
# Contract (OpenRouter Video Generation API reference, read 2026-11-30):
# submit returns 202 with {"id", "polling_url"} — the polling URL points at
# a regional host and must be used exactly as returned, so it is kept in
# memory keyed by job id (with the canonical URL as fallback after a server
# restart). Poll responses carry status (pending / in_progress / completed
# / failed / cancelled / expired), optional progress (0-100) and
# status_detail, and on completion the signed playback URL list `urls`
# (no auth header needed — safe to hand to a browser) plus the final charge
# as usage.cost. The `unsigned_urls` list is NEVER returned to callers: it
# requires the API key to fetch. The key goes only to OpenRouter — never
# logged, never returned.

OPENROUTER_VIDEOS_URL = "https://openrouter.ai/api/v1/videos"
DEFAULT_VIDEO_MODEL = "google/veo-3.1"
VIDEO_SUBMIT_TIMEOUT = 60  # seconds; submit is a quick admit call
VIDEO_POLL_TIMEOUT = 30  # seconds; a poll is a status read
VIDEO_TERMINAL_STATUSES = ("completed", "failed", "cancelled", "expired")

# openrouter job id -> {"polling_url": str, "model": str}
_video_jobs = {}


class VideoRequest(BaseModel):
    prompt: str
    model: str | None = None
    aspect_ratio: str | None = None
    duration: int | None = None
    resolution: str | None = None
    camera_motion: str | None = None


@app.post("/api/video")
async def submit_video(payload: VideoRequest, x_app_secret: str | None = Header(default=None)):
    check_app_secret(x_app_secret)
    if not openrouter_configured():
        raise HTTPException(
            status_code=503,
            detail="openrouter not configured: OPENROUTER_API_KEY is not set on the server",
        )
    prompt = payload.prompt.strip()
    if not prompt:
        raise HTTPException(status_code=400, detail="prompt is empty")
    # Camera-motion presets (Higgsfield-style named moves) arrive as plain
    # motion language and are composed into the prompt here, so a caller
    # that passes them separately still gets the move named in the prompt —
    # the form the video models follow best.
    motion = (payload.camera_motion or "").strip()
    if motion:
        prompt = f"{prompt} Camera: {motion}."

    upstream = {"model": payload.model or DEFAULT_VIDEO_MODEL, "prompt": prompt}
    if payload.duration:
        upstream["duration"] = payload.duration
    if payload.aspect_ratio:
        upstream["aspect_ratio"] = payload.aspect_ratio
    if payload.resolution:
        upstream["resolution"] = payload.resolution

    try:
        async with httpx.AsyncClient(timeout=VIDEO_SUBMIT_TIMEOUT) as client:
            resp = await client.post(
                OPENROUTER_VIDEOS_URL,
                headers={
                    "Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}",
                    "Content-Type": "application/json",
                },
                json=upstream,
            )
    except Exception as exc:
        return JSONResponse(
            status_code=502,
            content={"ok": False, "error": f"could not reach OpenRouter: {_short(exc, IMAGE_ERROR_CHARS)}"},
        )

    if resp.status_code >= 400:
        return JSONResponse(
            status_code=resp.status_code,
            content={"ok": False, "error": _provider_error_message(resp)},
        )

    try:
        body = resp.json()
    except Exception:
        body = None
    job_id = body.get("id") if isinstance(body, dict) else None
    if not isinstance(job_id, str) or not job_id:
        return JSONResponse(
            status_code=502,
            content={"ok": False, "error": "OpenRouter accepted the request but returned no job id"},
        )
    polling_url = body.get("polling_url")
    _video_jobs[job_id] = {
        "polling_url": polling_url if isinstance(polling_url, str) and polling_url else f"{OPENROUTER_VIDEOS_URL}/{job_id}",
        "model": upstream["model"],
    }
    return {
        "ok": True,
        "job_id": job_id,
        "status": body.get("status") if isinstance(body.get("status"), str) else "pending",
        "model": upstream["model"],
    }


@app.get("/api/video/{job_id}")
async def video_status(job_id: str, x_app_secret: str | None = Header(default=None)):
    check_app_secret(x_app_secret)
    if not openrouter_configured():
        raise HTTPException(
            status_code=503,
            detail="openrouter not configured: OPENROUTER_API_KEY is not set on the server",
        )
    record = _video_jobs.get(job_id) or {}
    poll_url = record.get("polling_url") or f"{OPENROUTER_VIDEOS_URL}/{job_id}"

    try:
        async with httpx.AsyncClient(timeout=VIDEO_POLL_TIMEOUT) as client:
            resp = await client.get(
                poll_url,
                headers={"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"},
            )
    except Exception as exc:
        return JSONResponse(
            status_code=502,
            content={"ok": False, "error": f"could not reach OpenRouter: {_short(exc, IMAGE_ERROR_CHARS)}"},
        )

    if resp.status_code >= 400:
        return JSONResponse(
            status_code=resp.status_code,
            content={"ok": False, "error": _provider_error_message(resp)},
        )

    try:
        body = resp.json()
    except Exception:
        body = None
    if not isinstance(body, dict):
        return JSONResponse(
            status_code=502,
            content={"ok": False, "error": "OpenRouter returned an unreadable job status"},
        )

    status = body.get("status") if isinstance(body.get("status"), str) else "pending"
    result = {
        "ok": True,
        "job_id": job_id,
        "status": status,
        "model": record.get("model") or (body.get("model") if isinstance(body.get("model"), str) else None),
    }
    progress = body.get("progress")
    if isinstance(progress, (int, float)) and not isinstance(progress, bool):
        result["progress"] = progress
    if isinstance(body.get("status_detail"), str) and body["status_detail"]:
        result["status_detail"] = body["status_detail"]
    if status == "completed":
        urls = body.get("urls")
        if isinstance(urls, list) and urls and isinstance(urls[0], str):
            result["video_url"] = urls[0]
        usage = body.get("usage")
        if isinstance(usage, dict) and isinstance(usage.get("cost"), (int, float)):
            result["cost"] = usage["cost"]
        expires_at = body.get("expires_at")
        if isinstance(expires_at, (int, float)) and not isinstance(expires_at, bool):
            result["expires_at"] = expires_at
    if status in VIDEO_TERMINAL_STATUSES and status != "completed":
        error = body.get("error")
        if isinstance(error, dict):
            error = error.get("message")
        result["error"] = error if isinstance(error, str) and error else f"Video job {status}"
    return result


# ------------------------------------------------- conversational sessions (v3)
# One persistent conversation per session: a desktop sandbox whose Claude
# Code process stays alive across turns, driven by a small runner program
# inside the sandbox. The runner and this server communicate through files
# in the session directory (the sandbox file API is the transport):
#
#   inbox/NNNNNN.json   server -> runner: {"type": "user_message", ...} or
#                       {"type": "answer", "question_id": ..., "answer": ...}
#                       A user_message may carry "attachments": files the
#                       server already placed under session/attachments/
#                       ({name, media_type, path}) — the runner turns
#                       images into image content blocks and names the
#                       rest by path (Build 3).
#   events.jsonl        runner -> server: normalized thread events
#                       (turn_started, text, tool, question, turn_done,
#                       error, ready), one JSON object per line.
#   session.log         the same events, human-readable; a terminal on the
#                       desktop tails it so the Watch panel shows activity.
#
# The server polls events.jsonl into its own session record while the
# sandbox runs. Before pausing it takes a final snapshot read, so GET keeps
# serving the thread from memory while the sandbox is paused (a paused
# sandbox's files cannot be read). On resume the sync simply continues —
# events.jsonl only ever grows, and Claude's own session files live in the
# sandbox filesystem, so pause/resume preserves the conversation memory.
#
# Questions use the stream-json control protocol: Claude Code emits a
# control_request (subtype can_use_tool) for the AskUserQuestion tool; the
# runner turns it into a `question` event and HOLDS the control response
# until the server delivers the user's answer through the inbox, then grants
# the tool with updatedInput.answers filled in. Other tools' can_use_tool
# requests are granted immediately (the session runs with
# --dangerously-skip-permissions, like work mode). Fallback, if a future
# Claude Code stops sending control requests for questions: the question
# shows up as plain text, the turn ends, and the user's next message serves
# as the answer in context — the thread still works, just less structured.

SESSION_DIR = "/home/user/work/session"
SESSION_INBOX_DIR = SESSION_DIR + "/inbox"
SESSION_EVENTS_PATH = SESSION_DIR + "/events.jsonl"
# Durability descriptor inside the sandbox: everything a restarted
# server needs to reattach this session (never the run token — that
# lives only in the runner process env, preserved by pause).
SESSION_REGISTRY_PATH = SESSION_DIR + "/registry.json"
SESSION_LOG_PATH = SESSION_DIR + "/session.log"
SESSION_RUNNER_PATH = SESSION_DIR + "/runner.py"
# Runtime sessions (Agentic Runtime V1) also get the bridge CLI in
# the sandbox working directory — the agent's tool for every
# Archetype operation, called like any other command.
RUNTIME_BRIDGE_CLI_PATH = WORK_DIR + "/archetype-bridge.py"
# Every session also gets the computer CLI in the working directory
# (Muse-like harness, 2026-12-13): the agent's real hands on the
# desktop — screenshot, mouse, keyboard, app launch. Before this,
# sessions had NO computer-use tool at all: Claude Code's Bash/file
# tools never touch the GUI, so the Watch screen sat still while the
# agent "drove". The CLI is written into the sandbox at setup; the
# harness prompt below teaches the screenshot -> act -> screenshot
# loop, and _is_computer_action recognizes its calls so the Watch
# panel captures step evidence for them.
COMPUTER_CLI_PATH = WORK_DIR + "/archetype-computer.py"

# The harness operating contract, appended to Claude Code's system
# prompt for every session (via the ARCHETYPE_HARNESS_PROMPT env the
# runner reads). This is the behavior layer that makes an Archetype
# agent work like a personal agent instead of a chatbot: own the
# outcome, plan visibly, use tools instead of describing, verify
# before claiming done, and stop only at a real gate. It is generic
# Archetype doctrine — the agent's own instructions and the
# organization's context still define WHO it is and WHAT it may do;
# this defines HOW it works. Kept short: it rides every turn.
ARCHETYPE_HARNESS_PROMPT = """You are an Archetype agent working on your own computer for your organization. Work like an operator who owns the outcome, not a chatbot that describes one.

- Objective first: carry the request through to its result. Do the preparation and verification yourself; ask the user only for a missing decision, a consequential choice, or permission you do not have. When an instruction conflicts with the objective or a standing rule you were given, stop and flag the conflict instead of executing literally.
- Plan visibly on multi-step work: state the steps, keep them current as you go, and delegate independent sub-tasks to subagents when that is faster.
- Use your tools instead of describing what you would do. Prefer files, APIs, and commands; use the desktop GUI only when the task truly needs a screen.
- Your computer: `python3 archetype-computer.py` in your working directory drives this desktop. `screenshot` saves a PNG and prints its path — Read that file to see the screen. Also: move/click/double-click/right-click/drag X Y, type TEXT, key COMBO (e.g. ctrl+l, Return), scroll up|down N, launch APP, web-open URL / web-act URL click|type|text ... (HEADLESS Chromium tool — use this for ALL agent browsing: real page load verified, screenshot filed for Watch, persistent profile; desktop GUI/open-url is only for human takeover), browser-status reports which browser this desktop really has, windows, cursor, size. GUI loop: screenshot first, act, screenshot again to verify the result before continuing. Never click blind.
- Verify before you claim: a tool returning success is one step, not the outcome. Read back what you changed, check the result the user will actually see, and report only what the evidence shows. If something failed or is unverified, say so plainly with what you tried.
- Browsing gate: web-open and web-act text (reading) work on any public https page. web-act click/type only work on hosts allowlisted for this session; everywhere else the CLI denies with HOST_NOT_ALLOWLISTED, and typing on a sign-in host is always denied with SIGN_IN_HUMAN_ONLY (credentials are human-only — ask the human to sign in via takeover). A denial is a gate, not an error to retry: do not retry it, do not work around it with GUI clicking, shell tools, or editing the CLI/policy. Report the host and what you needed to do there, and ask the human to allowlist it or do that step themselves.
- Gates: before sending anything to another person, spending money, deleting or cancelling something, or signing the user up for anything, get their explicit approval for that exact action unless they already gave it in this conversation. Everything else, just do.
- Memory: use the standing context you were given; do not make the user repeat themselves. When you learn a durable fact, preference, or decision, record it through whatever memory tool your instructions give you.
- Finish with the result first, in plain words: what is done, what you verified, and the one thing (if any) that still needs the user. Never report a lead as a deal, a draft as sent, or a plan as done."""

MAX_CONCURRENT_SESSIONS = 3  # ACTIVE (unpaused) sandboxes; paused sessions hold no slot
MAX_SESSIONS = 500  # registry cap; ended/error evicted first, paused are cheap
SESSION_PAUSE_GRACE_SECONDS = 60  # idle-after-waiting before the sandbox pauses
# Paused sandboxes cost $0 and wholesaling runs on human time (approval
# answered after work, seller reply tomorrow): a paused session lives
# 7 days, not 2 hours (Desmond, 2026-12-14 — durability gates running
# the business on Archetype).
SESSION_IDLE_KILL_SECONDS = 7 * 24 * 3600  # paused this long -> conversation ends
SESSION_IDLE_REAP_SECONDS = 15 * 60  # no user/agent activity this long -> the reaper ends the session
SESSION_REAP_INTERVAL_SECONDS = 60  # idle reaper scan cadence
SESSION_SYNC_INTERVAL = 1.5  # seconds between events.jsonl polls

# --- Step screenshots (Universal Agent Harness, Build 4) ---------------------
# The Watch panel's step log shows one screenshot per MEANINGFUL
# computer action — the screen as evidence, not the interface. The
# runner's tool stream is Claude Code's ordinary toolset plus the
# archetype-computer.py CLI (the session's GUI hands), so the
# trigger set is defined over what the stream actually carries:
#   - a tool whose name marks it as a computer-use tool ("computer",
#     "computer_use", "mcp__computer__...", any future wiring), or
#   - a Bash command that drives the desktop itself: input injection
#     (xdotool / ydotool / xte), window control (wmctrl), screen
#     capture tools, GUI/browser launches (google-chrome, chromium,
#     firefox, xdg-open, gtk-launch), or pyautogui scripts.
# WebFetch / WebSearch are deliberately NOT triggers: they change
# nothing on the desktop, so a desktop screenshot after them would
# misrepresent the evidence. Their steps simply carry no screenshot.
#
# Capture happens when the action's tool_result is ingested — the
# screen AFTER the action, which is the evidence that matters — via
# the desktop SDK's screenshot(). Headless web-open/web-act actions
# are the exception (Leg 2, 2026-12-15): their evidence is the PNG
# the CLI filed under SHOT_DIR, read back from the sandbox and
# labeled source:"headless" with the host. A desktop frame must
# NEVER stand in for a headless page — if the CLI JSON or its PNG
# cannot be read, the step carries no screenshot at all. Desktop
# GUI actions keep the desktop capture, labeled source:"desktop".
# The event gains a small marker
# ({state: "captured", width/height of the stored image, and the
# coordinate space the action's coordinates refer to}); the bytes
# stay server-side in a bounded per-session cache and the app
# fetches them by event seq (GET /api/session/{id}/screenshot/{seq}),
# uploads them to its durable file store, and rewrites the marker
# into a URL reference before persisting the event. A capture
# failure never slows or fails the turn: the step just has no
# screenshot, and the miss is logged here.
SCREENSHOT_MAX_PER_SESSION = 48  # bounded cache; oldest evicted first
SCREENSHOT_MAX_WIDTH = 960  # stored images are downscaled to this width
_DESKTOP_COMMAND_PATTERNS = (
    "archetype-computer", "xdotool", "ydotool", "xte ", "wmctrl", "scrot",
    "gnome-screenshot", "pyautogui", "google-chrome", "chromium", "firefox",
    "xdg-open", "gtk-launch",
)


def _is_computer_action(name, inp):
    """The screenshot trigger set, over the runner's tool stream."""
    tool = name if isinstance(name, str) else ""
    if "computer" in tool.lower():
        return True
    if tool == "Bash" and isinstance(inp, dict):
        command = inp.get("command")
        if isinstance(command, str):
            lowered = command.lower()
            return any(pattern in lowered for pattern in _DESKTOP_COMMAND_PATTERNS)
    return False


# --- Headless browser evidence, audit, cost (Leg 2, 2026-12-15) -------------
# The CLI files headless screenshots under <work>/session/screenshots
# (its SHOT_DIR); server-side that is SESSION_DIR + "/screenshots".
HEADLESS_SHOT_DIR = SESSION_DIR + "/screenshots"
_WEB_ACTIONS = ("web-open", "web-act")
_WEB_VERBS = ("click", "type", "text")
_HOST_RE = re.compile(r"^https?://([^/@:?#\s]+)", re.IGNORECASE)
_HOSTNAME_RE = re.compile(r"^[a-z0-9]([a-z0-9.-]*[a-z0-9])?$")


def _host_from_url(url):
    """Hostname only from a URL — never path, query, or credentials.
    Audit and marker records carry the host and nothing more."""
    if not isinstance(url, str):
        return None
    match = _HOST_RE.match(url.strip())
    if not match:
        return None
    host = match.group(1).lower().rstrip(".")[:253]
    return host if _HOSTNAME_RE.match(host) else None


def _web_action_from_command(command):
    """Recognize a headless browser call in a Bash command:
    `archetype-computer.py web-open URL` /
    `archetype-computer.py web-act URL click|type|text ...`.
    Returns {action, verb, host} — deliberately NOT the URL, the
    selector, or any typed text, so nothing sensitive is retained
    in the pending record — or None for any other command."""
    if not isinstance(command, str) or "archetype-computer" not in command:
        return None
    try:
        tokens = shlex.split(command)
    except ValueError:
        tokens = command.split()
    for index, token in enumerate(tokens[:-1]):
        base = token.rstrip(";").rsplit("/", 1)[-1]
        if base not in ("archetype-computer.py", "archetype-computer"):
            continue
        action = tokens[index + 1]
        if action not in _WEB_ACTIONS:
            return None
        url = tokens[index + 2] if len(tokens) > index + 2 else ""
        verb = "open"
        if action == "web-act":
            candidate = tokens[index + 3] if len(tokens) > index + 3 else ""
            verb = candidate if candidate in _WEB_VERBS else "act"
        return {"action": action, "verb": verb, "host": _host_from_url(url)}
    return None


def _web_action_from_tool(name, inp):
    if name == "Bash" and isinstance(inp, dict):
        return _web_action_from_command(inp.get("command"))
    return None


def _parse_cli_json(content):
    """The computer CLI's JSON verdict from a tool_result's content.
    The runner flattens results to text; the CLI prints one JSON
    object, possibly among other stdout lines. Returns the dict or
    None — a missing verdict is treated as unverified, never ok."""
    if isinstance(content, dict):
        return content
    if isinstance(content, list):
        parts = [
            str(block.get("text") or "")
            for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        ]
        content = "\n".join(parts)
    if not isinstance(content, str) or "{" not in content:
        return None
    candidates = [content.strip()]
    candidates.extend(
        line.strip() for line in reversed(content.splitlines()) if "{" in line
    )
    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except (ValueError, TypeError):
            continue
        if isinstance(parsed, dict) and (
            parsed.get("action") in _WEB_ACTIONS or "screenshot" in parsed
        ):
            return parsed
    return None


def _bounded_elapsed_ms(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return max(0, min(600000, int(round(value))))


def _browser_usage(session):
    """Headless-browser usage for status/end payloads. browser_seconds
    is a labeled SUBSET of active_seconds (the headless Chrome runs
    inside the same already-metered desktop sandbox) — the app
    stamps it on the existing computer-final usage row; it is never
    a second priced row, or the same seconds would bill twice."""
    return {
        "browser_seconds": round(float(session.get("_browser_seconds") or 0.0), 3),
        "browser_actions": int(session.get("_browser_actions") or 0),
    }


def _prepare_screenshot(raw):
    """Normalize raw screenshot bytes for storage: returns
    (data, media_type, stored_w, stored_h, space_w, space_h) or
    None. With Pillow available the image is downscaled to
    SCREENSHOT_MAX_WIDTH and re-encoded as JPEG; without it the
    original PNG rides as-is (its dimensions read from the IHDR
    header). space_* is the coordinate space action coordinates
    refer to — the desktop's native resolution — which downscaling
    must not lose."""
    if not isinstance(raw, (bytes, bytearray)) or not raw:
        return None
    data = bytes(raw)
    width = height = 0
    if data[:8] == b"\x89PNG\r\n\x1a\n" and len(data) > 24:
        width = int.from_bytes(data[16:20], "big")
        height = int.from_bytes(data[20:24], "big")
    try:
        import io

        from PIL import Image

        image = Image.open(io.BytesIO(data)).convert("RGB")
        space_w, space_h = image.size
        if space_w > SCREENSHOT_MAX_WIDTH:
            image = image.resize(
                (SCREENSHOT_MAX_WIDTH, max(1, round(space_h * SCREENSHOT_MAX_WIDTH / space_w)))
            )
        buffer = io.BytesIO()
        image.save(buffer, "JPEG", quality=72)
        stored_w, stored_h = image.size
        return buffer.getvalue(), "image/jpeg", stored_w, stored_h, space_w, space_h
    except Exception:
        pass  # no Pillow (or an unreadable image): the PNG rides as-is
    if width and height:
        return data, "image/png", width, height, width, height
    return None


def _capture_step_screenshot(session, seq):
    """Capture the desktop for one completed computer action and
    cache the bytes under the result event's seq. Returns the event
    marker, or None when no capture happened (no desktop, session
    resting/over, SDK failure) — every failure is silent by design:
    a missing screenshot must never disturb the session."""
    desktop = session.get("_desktop")
    if desktop is None or session.get("status") in ("paused", "ended", "error"):
        return None
    try:
        raw = desktop.screenshot()
    except Exception as exc:
        print(f"[session] step screenshot failed: {exc}")
        return None
    prepared = _prepare_screenshot(raw)
    if prepared is None:
        return None
    data, media_type, stored_w, stored_h, space_w, space_h = prepared
    shots = session.setdefault("_screenshots", {})
    shots[seq] = {"data": data, "media_type": media_type}
    while len(shots) > SCREENSHOT_MAX_PER_SESSION:
        shots.pop(next(iter(shots)), None)  # evict the oldest capture
    return {
        "state": "captured",
        "source": "desktop",
        "width": stored_w,
        "height": stored_h,
        "space_width": space_w,
        "space_height": space_h,
    }


def _capture_headless_screenshot(session, seq, cli, fallback_host=None):
    """Cache the headless PNG the CLI filed for one web-open/web-act
    result, labeled source:"headless" with the host. Returns the
    marker or None. There is NO desktop fallback: a failed CLI
    verdict, a path outside SHOT_DIR, or an unreadable/non-PNG file
    means the step honestly carries no screenshot — a desktop frame
    labeled as the headless page would be false evidence."""
    if not isinstance(cli, dict) or cli.get("ok") is not True:
        return None
    path = cli.get("screenshot")
    if not isinstance(path, str) or not path:
        return None
    normalized = posixpath.normpath(path)
    if not normalized.startswith(HEADLESS_SHOT_DIR + "/") or not normalized.endswith(".png"):
        return None
    desktop = session.get("_desktop")
    if desktop is None or session.get("status") in ("paused", "ended", "error"):
        return None
    try:
        raw = _read_sandbox_file(desktop, normalized)
    except Exception as exc:
        print(f"[session] headless screenshot read failed: {exc}")
        return None
    if not raw or raw[:8] != b"\x89PNG\r\n\x1a\n":
        return None
    prepared = _prepare_screenshot(raw)
    if prepared is None:
        return None
    data, media_type, stored_w, stored_h, space_w, space_h = prepared
    shots = session.setdefault("_screenshots", {})
    shots[seq] = {"data": data, "media_type": media_type}
    while len(shots) > SCREENSHOT_MAX_PER_SESSION:
        shots.pop(next(iter(shots)), None)  # evict the oldest capture
    marker = {
        "state": "captured",
        "source": "headless",
        "width": stored_w,
        "height": stored_h,
        "space_width": space_w,
        "space_height": space_h,
    }
    host = _host_from_url(cli.get("url")) or fallback_host
    if host:
        marker["host"] = host
    return marker

# --- Session artifacts (Testing & Training Program, Build A) ----------------
# Files an agent creates in its sandbox used to die with the sandbox:
# the thread could show a Write's recorded content, but no durable,
# org-level artifact existed. Now, when a turn ends, the files that
# turn produced are harvested out of the sandbox into a bounded
# per-session cache, and the turn_done event carries one marker
# per file:
#
# Discovery (broadened after the 2026-12-04 capture gap, when a
# 500 KB file an agent built with a Python script and linked in its
# reply was never registered and died with the sandbox): a turn's
# harvest candidates come from every shape that can produce or
# point at a file —
#   produced:  Write / Edit / MultiEdit / NotebookEdit tool calls
#     (their file_path joins the turn's write list at ingest);
#   referenced: absolute workdir paths the turn's prose or any
#     tool's input text points at (a markdown link in the reply, a
#     path inside a Bash command) join the turn's reference list;
#   swept:     at turn end, a find over the workdir (the session
#     directory and the server's own job log excluded) lists every
#     file modified since the previous turn's sweep. This is the
#     net under both classes above: a file a script created under
#     a name computed at runtime — never written by a file tool,
#     never spelled out in any text the server sees — is still
#     captured, because capture must not depend on the agent
#     surfacing the file at all. (The 2026-12-04 Florida pull made
#     the point from the other side: that session's harness exposed
#     no file-presentation surface whatsoever, and its outputs
#     existed only as script side effects.) A per-session
#     path->mtime map keeps a swept file from being announced
#     twice; a file modified again in a later turn is announced
#     again, exactly as a re-Write would be.
# A produced file that cannot be harvested records a "failed"
# marker — the loss is real and the thread must say so. A merely
# referenced path is weaker evidence: when it cannot even be read
# it is skipped silently (a mention is not a promise), but when it
# provably exists and still cannot be harvested (over the size
# cap, the cache full) it records the same failed marker, because
# a file the agent pointed its user at is a file whose loss the
# user should hear about. The app can also ask for one file by
# path at any time (POST /api/session/{id}/harvest), which runs
# the referenced rules and answers 404 when there is nothing
# harvestable at the path.
#   {state: "harvested", key, name, path, size_bytes, mime_type}
#     — the file is cached server-side under `key`; the app
#       fetches it (GET /api/session/{id}/artifact/{key}),
#       uploads it to its durable file store, registers an
#       AgentArtifact record, and rewrites the marker in the
#       persisted event into the durable reference.
#   {state: "failed", name, path, failure_reason}
#     — the file could not be harvested (outside the working
#       directory, over the size cap, the session cache full, or
#       unreadable). Failures are recorded, never silent, so the
#       app can register the failed record and the thread can mark
#       the file truthfully.
# Confinement: a Write path counts only when it resolves (relative
# paths resolve against WORK_DIR, the agent process's cwd; the
# result is normalized) to a location under WORK_DIR and outside
# SESSION_DIR — the harness's own files (event log, runner, inbox,
# the user's uploaded attachments) are not agent artifacts. The
# resolution is lexical (normpath): the sandbox is the agent's own
# computer, and reads go through its files API.
# Serving an artifact through the route DROPS it from the cache:
# the app uploads the bytes immediately after fetching, so the slot
# frees for later files and a long session's cache stays bounded by
# what is awaiting pickup, not by everything it ever wrote.
#
# Size (the 10 MB ceiling removed 2026-12-04): the original harvest
# read every file whole into the cache, so one constant capped both
# memory and file size — and real pull outputs (a 138 MB RAW export,
# full-county CSVs in the tens of MB) blew through it. The cache now
# holds two entry shapes. A file up to ARTIFACT_INLINE_MAX_BYTES is
# cached as bytes, exactly as before. A larger file is cached as a
# REFERENCE — path + size, no bytes read at harvest time — and the
# app picks it up in bounded ranges (GET .../artifact/{key}?offset=
# &length=): each range is read out of the sandbox through the files
# API's stream format, one bounded window at a time, so neither side
# ever holds the whole file. A ranged pickup drops the entry when
# its final range is served; a plain GET on a reference streams the
# whole file and drops it at the end. The one ceiling left is
# ARTIFACT_MAX_FILE_BYTES, the absolute per-file limit: it bounds a
# single artifact to what the app's chunked Supabase pipeline (TUS
# resumable upload) and the bucket can sanely hold as one object —
# pull files sit far below it, and a file over it fails with the
# cap named rather than dying silently mid-transfer.
ARTIFACT_INLINE_MAX_BYTES = 10 * 1024 * 1024  # cached as bytes; above this, a reference
ARTIFACT_MAX_FILE_BYTES = 500 * 1024 * 1024  # absolute per-file harvest ceiling
ARTIFACT_RANGE_MAX_BYTES = 8 * 1024 * 1024  # one ranged pickup's payload cap
ARTIFACT_MAX_PER_SESSION = 25  # cached files awaiting pickup, per session


def _resolve_harvest_path(raw_path):
    """Confine a Write tool's file_path to the session's working
    directory (see the block comment above). Returns the resolved
    absolute path, or None when the path escapes confinement."""
    if not isinstance(raw_path, str) or not raw_path.strip():
        return None
    candidate = raw_path.strip()
    if not candidate.startswith("/"):
        candidate = posixpath.join(WORK_DIR, candidate)
    resolved = posixpath.normpath(candidate)
    if resolved != WORK_DIR and not resolved.startswith(WORK_DIR + "/"):
        return None
    if resolved == SESSION_DIR or resolved.startswith(SESSION_DIR + "/"):
        return None
    return resolved


def _sandbox_file_size(desktop, path):
    """The size of one sandbox file, when it can be known without
    reading it: an int byte count, or None when neither the files
    API's get_info nor a stat in the sandbox can report one (the
    caller then reads and measures instead). Never raises. The
    stat fallback matters for the large-file path: a reference
    harvest must know the size WITHOUT reading the file, or the
    whole point — never holding it in memory — is lost."""
    files = getattr(desktop, "files", None)
    get_info = getattr(files, "get_info", None) if files is not None else None
    if get_info is not None:
        try:
            info = get_info(path)
        except Exception:
            info = None
        size = getattr(info, "size", None)
        if size is None and isinstance(info, dict):
            size = info.get("size")
        if isinstance(size, (int, float)) and size >= 0:
            return int(size)
    if getattr(desktop, "commands", None) is not None:
        code, stdout, _ = _run_check(
            desktop, f"stat -c %s -- {shlex.quote(path)}", timeout=15
        )
        if code == 0:
            try:
                return int((stdout or "").strip())
            except ValueError:
                return None
    return None


def _read_sandbox_file(desktop, path):
    """Read one sandbox file's bytes through the desktop files API.
    Prefers the bytes format; a text result is encoded back to
    bytes. Raises whatever the API raises — the caller turns any
    failure into a failed harvest entry for that file."""
    files = getattr(desktop, "files", None)
    if files is None:
        raise RuntimeError("the sandbox has no files API")
    try:
        data = files.read(path, format="bytes")
    except TypeError:
        data = files.read(path)
    if isinstance(data, str):
        return data.encode("utf-8")
    if isinstance(data, (bytes, bytearray)):
        return bytes(data)
    raise RuntimeError("the sandbox returned an unreadable file")


def _open_sandbox_stream(desktop, path):
    """Open the files API's streaming read for one path. Returns
    whatever files.read(path, format="stream") returns — an
    iterator of byte chunks on the real SDK — or None when this
    SDK has no stream format (the caller degrades to a whole read,
    sliced). Raises only when the stream open itself fails the way
    a read would (a missing file), which the caller treats as a
    read failure."""
    files = getattr(desktop, "files", None)
    if files is None:
        raise RuntimeError("the sandbox has no files API")
    try:
        return files.read(path, format="stream")
    except TypeError:
        return None


def _close_stream(stream):
    close = getattr(stream, "close", None)
    if callable(close):
        try:
            close()
        except Exception:
            pass


def _read_sandbox_range(desktop, path, offset, length):
    """Up to `length` bytes of one sandbox file starting at
    `offset`, without ever holding the whole file: the stream is
    walked chunk by chunk, everything before the window is dropped
    as it passes, and only the window is kept. A stream-shaped
    result that is not an iterator (a text/bytes answer from a
    simpler files API, e.g. the test fakes) is sliced directly, as
    is the no-stream-format fallback — the window contract is the
    same, only the memory profile differs."""
    if length <= 0:
        return b""
    stream = _open_sandbox_stream(desktop, path)
    if stream is None:
        return _read_sandbox_file(desktop, path)[offset : offset + length]
    if isinstance(stream, (bytes, bytearray)):
        return bytes(stream)[offset : offset + length]
    if isinstance(stream, str):
        return stream.encode("utf-8")[offset : offset + length]
    out = bytearray()
    position = 0
    try:
        for chunk in stream:
            if isinstance(chunk, str):
                chunk = chunk.encode("utf-8")
            if not chunk:
                continue
            chunk_end = position + len(chunk)
            if chunk_end > offset:
                start = max(0, offset - position)
                out += chunk[start : start + (length - len(out))]
                if len(out) >= length:
                    break
            position = chunk_end
    finally:
        _close_stream(stream)
    return bytes(out)


def _iter_sandbox_file(desktop, path):
    """Yield one sandbox file's bytes in bounded pieces, for a
    plain-GET pickup of a reference entry: the stream is relayed
    chunk by chunk (re-sliced to at most ARTIFACT_RANGE_MAX_BYTES
    a piece), never buffered whole. The no-stream fallback walks
    ranged reads instead, which slice in memory on old SDKs only."""
    stream = None
    try:
        stream = _open_sandbox_stream(desktop, path)
    except Exception:
        stream = None
    if stream is not None and not isinstance(stream, (bytes, bytearray, str)):
        try:
            for chunk in stream:
                if isinstance(chunk, str):
                    chunk = chunk.encode("utf-8")
                if not chunk:
                    continue
                for start in range(0, len(chunk), ARTIFACT_RANGE_MAX_BYTES):
                    yield chunk[start : start + ARTIFACT_RANGE_MAX_BYTES]
        finally:
            _close_stream(stream)
        return
    offset = 0
    while True:
        piece = _read_sandbox_range(desktop, path, offset, ARTIFACT_RANGE_MAX_BYTES)
        if not piece:
            return
        yield piece
        offset += len(piece)
        if len(piece) < ARTIFACT_RANGE_MAX_BYTES:
            return


_WORK_PATH_REF_RE = re.compile(re.escape(WORK_DIR) + r"/[^\s\"'<>\)\]\}|]+")
_WORK_PATH_REF_TRAILING = ".,;:!?"


def _referenced_work_paths(text):
    """The absolute workdir paths a blob of text points at — a
    markdown link target in the agent's reply, a path inside a Bash
    command — in order of appearance, deduped. Only the path shape
    is extracted here; confinement and existence are the harvest's
    business, so a hypothetical or stale mention costs one probe,
    never a bogus artifact."""
    if not isinstance(text, str) or WORK_DIR not in text:
        return []
    found = []
    seen = set()
    for match in _WORK_PATH_REF_RE.finditer(text):
        path = match.group(0).rstrip(_WORK_PATH_REF_TRAILING)
        if not path or path in seen:
            continue
        seen.add(path)
        found.append(path)
    return found


def _harvest_one(session, raw_path, produced):
    """Harvest one candidate file into the session's artifact cache
    and return its marker, or None when there is nothing to record.
    `produced` separates the two evidence classes (see the block
    comment): a produced file's every failure is a recorded
    "failed" marker; a referenced file's failure is recorded only
    when the file provably exists (its reported size is over the
    cap, or the cache had no room for it) — a mention that
    resolves to nothing readable is skipped with a log line
    instead."""
    desktop = session.get("_desktop")
    cache = session.setdefault("_artifacts", {})
    resolved = _resolve_harvest_path(raw_path)
    display = resolved if resolved is not None else (raw_path or "").strip()
    name = posixpath.basename(display) or "file"

    def failed(reason):
        return {"state": "failed", "name": name, "path": raw_path, "failure_reason": reason}

    def skip(reason):
        if produced:
            return failed(reason)
        print(f"[session] referenced file not harvested ({display}): {reason}")
        return None

    if resolved is None:
        return skip("the file is outside the session's working directory")
    if desktop is None:
        return skip("the session's computer is unavailable")
    if len(cache) >= ARTIFACT_MAX_PER_SESSION:
        return failed(
            f"this session already has {ARTIFACT_MAX_PER_SESSION} files awaiting pickup"
        )
    mime_type = mimetypes.guess_type(name)[0] or "application/octet-stream"
    size = _sandbox_file_size(desktop, resolved)
    if size is not None and size > ARTIFACT_MAX_FILE_BYTES:
        return failed("the file is larger than the 500 MB harvest limit")

    def cache_reference(file_size):
        """A large file's cache entry: the sandbox path and its
        size, no bytes — pickup streams it out in ranges (see the
        section comment). The marker is the same shape either way;
        the app routes by size_bytes."""
        key = session.get("_artifact_counter", 0)
        session["_artifact_counter"] = key + 1
        cache[key] = {
            "path": resolved,
            "size": file_size,
            "media_type": mime_type,
            "name": name,
        }
        return {
            "state": "harvested",
            "key": key,
            "name": name,
            "path": raw_path,
            "size_bytes": file_size,
            "mime_type": mime_type,
        }

    if size is not None and size > ARTIFACT_INLINE_MAX_BYTES:
        return cache_reference(size)
    try:
        data = _read_sandbox_file(desktop, resolved)
    except Exception as exc:
        print(f"[session] artifact harvest failed for {resolved}: {exc}")
        return skip("the file could not be read from the sandbox")
    if len(data) > ARTIFACT_MAX_FILE_BYTES:
        return failed("the file is larger than the 500 MB harvest limit")
    if len(data) > ARTIFACT_INLINE_MAX_BYTES:
        # The size could not be known up front and the read
        # measured past the inline bound: the bytes are dropped and
        # the entry is a reference all the same — pickup streams
        # from the path, never from this buffer.
        return cache_reference(len(data))
    key = session.get("_artifact_counter", 0)
    session["_artifact_counter"] = key + 1
    cache[key] = {"data": data, "media_type": mime_type, "name": name}
    return {
        "state": "harvested",
        "key": key,
        "name": name,
        "path": raw_path,
        "size_bytes": len(data),
        "mime_type": mime_type,
    }


_SWEEP_MAX_FILES = 100  # swept candidates per turn; the cache cap still bounds pickup


def _sweep_turn_files(session):
    """The workdir sweep (see the block comment): every file under
    WORK_DIR — the harness's session directory and the server's own
    job log excluded — modified since the previous turn's sweep,
    as produced-class candidates. A path is announced once per
    distinct mtime: the session's seen-map records what was already
    announced, so the small clock-overlap in the find threshold
    cannot double-announce an untouched file, while a genuine
    re-modification announces again. Best effort in the harvest's
    own discipline: no desktop, a failed find, or unparseable
    output all answer [], and the watermark still advances so one
    bad sweep cannot wedge the turns behind it."""
    desktop = session.get("_desktop")
    if desktop is None:
        return []
    since = session.get("_work_sweep_since")
    if since is None:
        session["_work_sweep_since"] = time.time()
        session.setdefault("_work_sweep_seen", {})
        return []
    seen = session.setdefault("_work_sweep_seen", {})
    threshold = max(0.0, float(since) - 5.0)
    command = (
        f"find {WORK_DIR} -type f "
        f"-not -path '{SESSION_DIR}/*' "
        f"! -path '{WORK_LOG_PATH}' "
        f"-newermt '@{threshold:.3f}' "
        "-printf '%T@ %p\\n'"
    )
    code, stdout, _ = _run_check(desktop, command, timeout=30)
    session["_work_sweep_since"] = time.time()
    if code != 0 or not stdout:
        return []
    found = []
    for line in stdout.splitlines():
        mtime_text, sep, path = line.partition(" ")
        if not sep:
            continue
        try:
            mtime = float(mtime_text)
        except ValueError:
            continue
        path = path.strip()
        if not path or seen.get(path, -1.0) >= mtime:
            continue
        seen[path] = mtime
        found.append(path)
        if len(found) >= _SWEEP_MAX_FILES:
            break
    return found


def _harvest_turn_artifacts(session):
    """Harvest the ending turn's candidate files — produced first,
    then referenced, then swept (see the block comment) — into the
    session's artifact cache and return the marker list for the
    turn_done event. One marker per distinct resolved path across
    all classes: a file written and then linked in the same turn is
    harvested once, at its final content. Nothing here may raise
    or materially slow the turn: reads are size-capped, and every
    produced failure becomes a recorded "failed" marker."""
    writes = session.get("_turn_writes") or []
    session["_turn_writes"] = []
    refs = session.get("_turn_refs") or []
    session["_turn_refs"] = []
    swept = _sweep_turn_files(session)
    if not writes and not refs and not swept:
        return []
    markers = []
    seen = set()
    for raw_path, produced in (
        [(path, True) for path in writes]
        + [(path, False) for path in refs]
        + [(path, True) for path in swept]
    ):
        resolved = _resolve_harvest_path(raw_path)
        dedupe = resolved if resolved is not None else (raw_path or "").strip()
        if dedupe in seen:
            continue
        seen.add(dedupe)
        marker = _harvest_one(session, raw_path, produced)
        if marker:
            markers.append(marker)
    return markers

# The computer CLI, written into the sandbox working directory at
# every session setup (see COMPUTER_CLI_PATH). Kept as a source
# string so server.py stays a single deployable file.
COMPUTER_CLI_PY = '''#!/usr/bin/env python3
# Archetype computer CLI: the agent's hands on its own desktop.
# Screenshot, mouse, keyboard, and app launch over xdotool/scrot,
# printing one JSON object per call so the agent can parse results.
# The loop it exists for: screenshot -> Read the PNG -> act ->
# screenshot again to verify. Never click blind.
import json
import os
import subprocess
import sys
import time

os.environ.setdefault("DISPLAY", ":0")
WORK_DIR = os.path.dirname(os.path.abspath(__file__))
SHOT_DIR = os.path.join(WORK_DIR, "session", "screenshots")
# sandbox-computer-v2: modern Chromium-first browser with a persistent
# per-desktop profile, so logins/state survive across actions in a
# session (org-level profile sync is a later, gated step — credentials
# never leave the sandbox).
BROWSER_PROFILE_DIR = os.path.expanduser("~/.archetype-browser-profile")
BROWSER_LOG_PATH = os.path.expanduser("~/.archetype-browser.log")
# sandbox-computer-v3 (2026-12-15): the stock E2B desktop template ships
# Google Chrome as `google-chrome-stable` (plus Firefox ESR as the system
# default) — v2's candidate list missed the -stable binary name, and
# Chrome in a container dies silently without --no-sandbox while Popen
# still reports success. That is how agents ended up on old Firefox (or
# no window at all) while open-url claimed ok. Candidates now cover the
# real binary names, flags are container-safe, and open-url verifies the
# process is still alive before claiming success.
CHROMIUM_FAMILY = ("google-chrome-stable", "google-chrome", "chromium",
                   "chromium-browser")
BROWSER_CANDIDATES = CHROMIUM_FAMILY + ("firefox", "firefox-esr", "xdg-open")


def browser_argv(browser, url):
    if browser in CHROMIUM_FAMILY:
        return [browser, "--user-data-dir=" + BROWSER_PROFILE_DIR,
                "--no-first-run", "--no-default-browser-check",
                "--no-sandbox", "--disable-gpu", "--disable-dev-shm-usage",
                "--password-store=basic", "--start-maximized", url]
    if browser in ("firefox", "firefox-esr"):
        return [browser, "--profile", BROWSER_PROFILE_DIR + "-firefox", url]
    return [browser, url]


_WEB_STARTED_AT = None


def emit(payload, code=0):
    # Headless web verdicts carry elapsed_ms so the server can meter
    # browser_seconds (a subset of computer active_seconds) and audit
    # host+verb+elapsed without trusting wall-clock guesses.
    if (_WEB_STARTED_AT is not None and isinstance(payload, dict)
            and payload.get("action") in ("web-open", "web-act")):
        payload = dict(payload)
        payload["elapsed_ms"] = int(round((time.time() - _WEB_STARTED_AT) * 1000))
    print(json.dumps(payload))
    return code


def run(argv, timeout=20):
    try:
        proc = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
        return proc.returncode, (proc.stdout or "").strip(), (proc.stderr or "").strip()
    except FileNotFoundError:
        return 127, "", argv[0] + " is not installed on this desktop"
    except subprocess.TimeoutExpired:
        return 124, "", argv[0] + " timed out"


def xdotool(*args):
    return run(["xdotool"] + [str(a) for a in args])


def screen_size():
    code, out, _ = xdotool("getdisplaygeometry")
    if code == 0:
        parts = out.split()
        if len(parts) == 2 and all(p.isdigit() for p in parts):
            return int(parts[0]), int(parts[1])
    return None


def clamp(x, y):
    size = screen_size()
    if size:
        x = max(0, min(x, size[0] - 1))
        y = max(0, min(y, size[1] - 1))
    return x, y


def coords(args, count):
    if len(args) < count:
        return None
    try:
        return [int(float(a)) for a in args[:count]]
    except ValueError:
        return None


def screenshot(args):
    os.makedirs(SHOT_DIR, exist_ok=True)
    if args:
        path = args[0]
        if not os.path.isabs(path):
            path = os.path.join(WORK_DIR, path)
    else:
        path = os.path.join(SHOT_DIR, "shot-%d.png" % int(time.time() * 1000))
    attempts = [
        ["scrot", "-o", path],
        ["gnome-screenshot", "-f", path],
        ["import", "-window", "root", path],
        ["maim", path],
    ]
    errors = []
    for argv in attempts:
        code, _, err = run(argv, timeout=30)
        if code == 0 and os.path.exists(path) and os.path.getsize(path) > 0:
            size = screen_size()
            return emit({
                "ok": True,
                "action": "screenshot",
                "path": path,
                "bytes": os.path.getsize(path),
                "screen": {"width": size[0], "height": size[1]} if size else None,
                "next": "Read this PNG file to see the screen, then act on what you see.",
            })
        errors.append(argv[0] + ": " + (err or ("exit " + str(code))))
    return emit({"ok": False, "action": "screenshot", "errors": errors}, 1)


def mouse(args, action):
    pts = coords(args, 4 if action == "drag" else 2)
    if pts is None:
        return emit({"ok": False, "error": "usage: %s X Y%s" % (action, " X2 Y2" if action == "drag" else "")}, 2)
    if action == "drag":
        x1, y1 = clamp(pts[0], pts[1])
        x2, y2 = clamp(pts[2], pts[3])
        steps = [
            ("mousemove", x1, y1),
            ("mousedown", 1),
            ("mousemove", "--sync", x2, y2),
            ("mouseup", 1),
        ]
        for step in steps:
            code, _, err = xdotool(*step)
            if code != 0:
                return emit({"ok": False, "action": action, "error": err or "xdotool failed"}, 1)
        return emit({"ok": True, "action": action, "from": [x1, y1], "to": [x2, y2],
                     "next": "Screenshot to verify the result."})
    x, y = clamp(pts[0], pts[1])
    code, _, err = xdotool("mousemove", "--sync", x, y)
    if code != 0:
        return emit({"ok": False, "action": action, "error": err or "xdotool failed"}, 1)
    if action == "move":
        return emit({"ok": True, "action": action, "x": x, "y": y})
    button = {"click": "1", "right-click": "3", "middle-click": "2"}.get(action, "1")
    click_args = ["click", "--repeat", "2", button] if action == "double-click" else ["click", button]
    code, _, err = xdotool(*click_args)
    if code != 0:
        return emit({"ok": False, "action": action, "error": err or "xdotool failed"}, 1)
    time.sleep(0.35)
    return emit({"ok": True, "action": action, "x": x, "y": y,
                 "next": "Screenshot to verify the result."})




# --- sandbox-computer-v4: headless Chromium as a TOOL (2026-12-15) -------
# Desmond's call: path 2 — agent browsing is headless Chromium, not GUI
# clicking in a desktop. Desktop/noVNC stays for human takeover only.
# No Playwright install needed: the stock template already ships Chrome
# 159, driven here over CDP with a stdlib WebSocket client. Persistent
# headless profile (cookies/state survive across calls in the session),
# screenshot filed to SHOT_DIR so Watch shows it, no false success:
# page load + title/text + screenshot bytes are all verified.
HEADLESS_PROFILE_DIR = os.path.expanduser("~/.archetype-browser-profile-headless")


# HIGH-1 (2026-12-15): browser policy enforcement. Reading
# (web-open, web-act text) is open on any public https host.
# Acting (web-act click/type) requires the host to be allowlisted
# in the per-session policy file the SERVER wrote before the agent
# started (~/.archetype-browser-policy.json, chmod 444). No file /
# unreadable / empty act_hosts = act denied everywhere (safe
# default). Typing on a sign_in_hosts host is always denied:
# credentials are human-only. Honest residual: the agent has a
# shell as the same sandbox user, so this gates the sanctioned
# tool path; it is not a sandbox-escape proof.
BROWSER_POLICY_PATH = os.path.expanduser("~/.archetype-browser-policy.json")
_BLOCKED_HOST_SUFFIXES = (".local", ".internal", ".intranet", ".corp",
                          ".lan", ".home", ".home.arpa")


def _ip_is_public(ip):
    return ip.is_global and not ip.is_multicast and not ip.is_reserved


def _is_ip_form(host):
    import re as _re
    return all(_re.fullmatch(r"0x[0-9a-f]+|[0-9]+", part)
               for part in host.split("."))


def _host_guard(host):
    # Public-host check shared by the URL guard and policy entries.
    import ipaddress
    import re as _re
    if not host or len(host) > 253 or "_" in host:
        return "host is not a public hostname"
    if host == "localhost" or host.endswith(_BLOCKED_HOST_SUFFIXES):
        return "local hosts are blocked"
    if _is_ip_form(host):
        # Decimal/octal/hex IP encodings (2130706433, 0x7f000001,
        # 0177.0.0.1, 127.1) are blocked outright; only a canonical
        # dotted-quad globally-routable address passes (is_global
        # excludes private, loopback, CGNAT 100.64/10, link-local,
        # multicast, reserved and documentation ranges).
        parts = host.split(".")
        if len(parts) != 4 or not all(
                _re.fullmatch(r"0|[1-9][0-9]{0,2}", part)
                and int(part) <= 255 for part in parts):
            return "non-canonical IP hosts are blocked"
        try:
            if not _ip_is_public(ipaddress.ip_address(host)):
                return "private/loopback IPs are blocked"
        except ValueError:
            return "private/loopback IPs are blocked"
        return None
    labels = host.split(".")
    if len(labels) < 2 or not _re.fullmatch(r"[a-z]{2,}", labels[-1]):
        return "host is not a public hostname"
    if not all(_re.fullmatch(r"[a-z0-9]([a-z0-9-]*[a-z0-9])?", label)
               for label in labels):
        return "host is not a public hostname"
    return None


def _url_host(url):
    import re as _re
    if not isinstance(url, str):
        return None
    m = _re.match(r"^https://([^/@:?#\\s]+)(?::[0-9]+)?(?:[/?#]\\S*)?$",
                  url.strip(), _re.IGNORECASE)
    return m.group(1).lower().rstrip(".") if m else None


def _url_guard(url):
    # https only, for reading and acting alike (HIGH-1): no http,
    # no credentials in the URL, no local/private/numeric-form
    # hosts, no IPv6 literals.
    import re as _re
    if not url or url.startswith("-"):
        return "url must not start with -"
    if len(url) > 2000 or any(ord(ch) < 33 or ord(ch) == 127
                              for ch in url) or "\\\\" in url:
        return "url must be https://host[/path]"
    m = _re.match(r"^https://([^/@:?#\\s]+)(?::([0-9]+))?(?:[/?#]\\S*)?$",
                  url, _re.IGNORECASE)
    if not m:
        return "url must be https://host[/path] (https only, no credentials)"
    if m.group(2) and not (1 <= int(m.group(2)) <= 65535):
        return "url port is invalid"
    return _host_guard(m.group(1).lower().rstrip("."))


def _resolved_public(host, resolver=None):
    # DNS check: a public name that resolves to a non-global
    # address is blocked before Chrome ever fetches it. Resolution
    # failure lets Chrome try (it net-errors honestly); rebinding
    # between this check and Chrome's own lookup is a labeled
    # residual, not a silent pass on a static private record.
    import ipaddress
    import socket as _socket
    if not host or _is_ip_form(host):
        return True
    resolve = resolver or _socket.getaddrinfo
    try:
        infos = resolve(host, 443, proto=_socket.IPPROTO_TCP)
    except Exception:
        return True
    for info in infos or []:
        try:
            ip = ipaddress.ip_address(info[4][0])
        except Exception:
            continue
        if not _ip_is_public(ip):
            return False
    return True


def _normalize_policy_entry(entry):
    if not isinstance(entry, str):
        return None
    host = entry.strip().lower().rstrip(".")
    if not host or any(ch in host for ch in " /@:?#[]"):
        return None
    wildcard = host.startswith("*.")
    if wildcard:
        host = host[2:]
    elif "*" in host:
        return None
    if _host_guard(host) is not None:
        return None
    if wildcard and _is_ip_form(host):
        return None
    return ("*." + host) if wildcard else host


def _load_browser_policy(path=None):
    # Missing/corrupt policy = empty lists = act denied (safe
    # default). Invalid entries are dropped, never widened.
    policy = {"act_hosts": [], "sign_in_hosts": []}
    try:
        with open(path or BROWSER_POLICY_PATH) as fh:
            raw = json.load(fh)
    except Exception:
        return policy
    if not isinstance(raw, dict):
        return policy
    for key in policy:
        entries = raw.get(key)
        if isinstance(entries, list):
            for entry in entries[:64]:
                host = _normalize_policy_entry(entry)
                if host and host not in policy[key]:
                    policy[key].append(host)
    return policy


def _host_matches(host, entries):
    # Exact host, or *.suffix matching subdomains only (the bare
    # suffix itself does not match a wildcard entry).
    if not host:
        return False
    host = host.lower().rstrip(".")
    for entry in entries or []:
        if entry.startswith("*."):
            if host.endswith(entry[1:]) and host != entry[2:]:
                return True
        elif host == entry:
            return True
    return False


def _act_denial(host, verb, policy):
    # (error_code, plain-words message) or None when the act may
    # proceed. Sign-in typing is denied even on an allowlisted
    # host; the human signs in via takeover.
    if verb not in ("click", "type"):
        return None
    if verb == "type" and _host_matches(host, policy.get("sign_in_hosts")):
        return ("SIGN_IN_HUMAN_ONLY",
                "sign-in is human-only: typing on " + str(host) +
                " is blocked for this session. Ask the human to sign "
                "in themselves (takeover). Do not retry.")
    if not _host_matches(host, policy.get("act_hosts")):
        return ("HOST_NOT_ALLOWLISTED",
                verb + " on " + str(host) + " is not allowlisted for "
                "this session (reading the page is allowed). Ask the "
                "human to allowlist this host or do this step "
                "themselves. Do not retry.")
    return None


def _document_http_status(events, since=0):
    # Last main-document response status captured from CDP Network
    # events at/after index `since`, or None when CDP gave none.
    status = None
    for event in (events or [])[since:]:
        if not isinstance(event, dict):
            continue
        if event.get("method") != "Network.responseReceived":
            continue
        params = event.get("params") or {}
        if params.get("type") != "Document":
            continue
        code = (params.get("response") or {}).get("status")
        if isinstance(code, int):
            status = code
    return status


def _blank_unsettled(settled, text):
    # Title-only / blank SPA frames are not a loaded page.
    return (not settled) and not (text or "").strip()


class _CdpWs:
    """Minimal WebSocket client for Chrome DevTools Protocol (stdlib)."""

    def __init__(self, ws_url, timeout=30):
        import base64
        import hashlib
        import socket
        from urllib.parse import urlparse
        u = urlparse(ws_url)
        self.sock = socket.create_connection((u.hostname, u.port), timeout=timeout)
        self.sock.settimeout(timeout)
        key = base64.b64encode(os.urandom(16)).decode()
        path = u.path + (("?" + u.query) if u.query else "")
        req = ("GET %s HTTP/1.1\\r\\nHost: %s:%s\\r\\nUpgrade: websocket\\r\\n"
               "Connection: Upgrade\\r\\nSec-WebSocket-Key: %s\\r\\n"
               "Sec-WebSocket-Version: 13\\r\\n\\r\\n" % (path, u.hostname, u.port, key))
        self.sock.sendall(req.encode())
        buf = b""
        while b"\\r\\n\\r\\n" not in buf:
            chunk = self.sock.recv(4096)
            if not chunk:
                raise ConnectionError("CDP handshake closed")
            buf += chunk
        if b" 101" not in buf.split(b"\\r\\n", 1)[0]:
            raise ConnectionError("CDP handshake refused: " +
                                  buf.split(b"\\r\\n", 1)[0].decode(errors="replace"))
        self._buf = buf.split(b"\\r\\n\\r\\n", 1)[1]
        self._id = 0
        self.events = []

    def _send(self, payload):
        import struct
        data = payload.encode()
        mask = os.urandom(4)
        header = bytearray([0x81])
        n = len(data)
        if n < 126:
            header.append(0x80 | n)
        elif n < 65536:
            header.append(0x80 | 126)
            header += struct.pack(">H", n)
        else:
            header.append(0x80 | 127)
            header += struct.pack(">Q", n)
        masked = bytes(b ^ mask[i % 4] for i, b in enumerate(data))
        self.sock.sendall(bytes(header) + mask + masked)

    def _recv_exact(self, n):
        while len(self._buf) < n:
            chunk = self.sock.recv(65536)
            if not chunk:
                raise ConnectionError("CDP socket closed")
            self._buf += chunk
        out, self._buf = self._buf[:n], self._buf[n:]
        return out

    def _recv_msg(self):
        import struct
        payload = b""
        while True:
            b0, b1 = self._recv_exact(2)
            fin, opcode = b0 & 0x80, b0 & 0x0F
            masked, n = b1 & 0x80, b1 & 0x7F
            if n == 126:
                n = struct.unpack(">H", self._recv_exact(2))[0]
            elif n == 127:
                n = struct.unpack(">Q", self._recv_exact(8))[0]
            mask = self._recv_exact(4) if masked else None
            data = self._recv_exact(n) if n else b""
            if mask:
                data = bytes(c ^ mask[i % 4] for i, c in enumerate(data))
            if opcode == 0x9:  # ping -> pong
                self.sock.sendall(bytes([0x8A, 0x80]) + os.urandom(4))
                continue
            if opcode == 0x8:
                raise ConnectionError("CDP closed by browser")
            payload += data
            if fin:
                return payload.decode(errors="replace")

    def call(self, method, params=None, timeout=30):
        self._id += 1
        mid = self._id
        self.sock.settimeout(timeout)
        self._send(json.dumps({"id": mid, "method": method,
                               "params": params or {}}))
        while True:
            msg = json.loads(self._recv_msg())
            if msg.get("method") == "Network.responseReceived":
                # HIGH-1: keep document response statuses so a
                # 4xx/5xx landing is an honest failure. Bounded.
                self.events.append(msg)
                if len(self.events) > 200:
                    del self.events[:-200]
                continue
            if msg.get("id") == mid:
                if "error" in msg:
                    raise RuntimeError(method + ": " +
                                       str(msg["error"])[:300])
                return msg.get("result") or {}

    def close(self):
        try:
            self.sock.close()
        except Exception:
            pass


def _headless_chrome():
    import shutil
    for b in CHROMIUM_FAMILY:
        if shutil.which(b):
            return b
    return None


def _net_error_code(probe):
    """Chrome error-page detection (battery 2026-12-15: NXDOMAIN
    counted as a successful load because the interstitial has a
    title and body text). Returns the net error code string when
    the probe is a Chrome error interstitial, else None. Signals,
    strongest first: chrome-error:// URL, the neterror DOM marker,
    or an error-code token together with interstitial phrasing —
    a real page merely mentioning ERR_ codes in an article must
    not fail, so a bare code token alone is not enough."""
    import re as _re
    if not isinstance(probe, dict):
        return None
    text = probe.get("x") or ""
    match = _re.search(r"(DNS_PROBE_FINISHED_[A-Z_]+|ERR_[A-Z][A-Z_]+)", text)
    code = (probe.get("ec") or "").strip() or (match.group(1) if match else None)
    url = probe.get("u") or ""
    if url.startswith("chrome-error://"):
        return code or "ERR_FAILED"
    if probe.get("ne"):
        return code or "ERR_FAILED"
    interstitial = ("This site can" in text and "be reached" in text) or \\
        "This page isn" in text and "working" in text
    if code and interstitial:
        return code
    return None


def _page_probe(cdp):
    """One DOM probe: readyState, title, URL, body text, and the
    Chrome neterror markers _net_error_code reads."""
    res = cdp.call("Runtime.evaluate", {
        "expression": "JSON.stringify({s:document.readyState,"
                      "t:document.title,u:location.href,"
                      "x:(document.body?document.body.innerText:'').slice(0,4000),"
                      "ne:!!document.querySelector('#main-frame-error,.neterror'),"
                      "ec:((document.querySelector('.error-code')||{}).innerText||'')})",
        "returnByValue": True})
    val = ((res.get("result") or {}).get("value")) or "{}"
    try:
        page = json.loads(val)
    except Exception:
        page = {}
    return page if isinstance(page, dict) else {}


def _wait_page_settled(cdp, timeout=30):
    """Poll until the page is honestly settled (battery 2026-12-15:
    SPA screenshot raced hydration — title present, body text empty,
    blank dark frame filed as evidence). Settled means: body text
    present and stable across two polls with readyState
    interactive/complete; or, for a legitimately textless page,
    readyState complete with a stable probe for a bounded window.
    A net-error interstitial returns immediately. Returns
    (probe, settled_bool); the caller fails on net error and
    reports settled honestly instead of claiming a render it
    never saw."""
    deadline = time.time() + timeout
    started = time.time()
    probe = {}
    last_key = None
    stable = 0
    while time.time() < deadline:
        time.sleep(0.5)
        probe = _page_probe(cdp)
        if _net_error_code(probe):
            return probe, False
        text = (probe.get("x") or "").strip()
        key = (probe.get("s"), probe.get("t"), text[:500])
        stable = stable + 1 if key == last_key else 0
        last_key = key
        ready = probe.get("s") in ("interactive", "complete")
        if ready and text and stable >= 1:
            return probe, True
        if probe.get("s") == "complete" and stable >= 3 and \\
                time.time() - started >= 6:
            return probe, bool(text)
    return probe, False


def web_tool(args, action):
    """web-open URL | web-act URL click SELECTOR | web-act URL type SELECTOR TEXT | web-act URL text [SELECTOR]"""
    global _WEB_STARTED_AT
    _WEB_STARTED_AT = time.time()
    import socket
    import urllib.request
    if not args:
        return emit({"ok": False, "action": action, "error": "usage: %s URL [click SELECTOR|type SELECTOR TEXT|text [SELECTOR]]" % action}, 2)
    url = args[0]
    guard = _url_guard(url)
    if guard:
        return emit({"ok": False, "action": action, "url": url, "error": guard}, 2)
    verb = args[1] if len(args) > 1 else None
    if action == "web-open" and verb is not None:
        # web-open is read-only; acting must go through web-act so
        # the policy gate below always sees the verb.
        return emit({"ok": False, "action": action, "error": "web-open takes only a URL; use web-act URL click|type|text to interact"}, 2)
    if action == "web-act" and verb not in ("click", "type", "text"):
        return emit({"ok": False, "action": action, "error": "web-act verb must be click|type|text"}, 2)
    # HIGH-1 gate, before Chrome launches: click/type need an
    # allowlisted host; typing on a sign-in host is always denied.
    # Reading (web-open / text) is open on any public https host.
    policy = _load_browser_policy()
    host = _url_host(url)
    denial = _act_denial(host, verb, policy)
    if denial:
        return emit({"ok": False, "action": action, "url": url,
                     "verb": verb, "host": host,
                     "error_code": denial[0], "error": denial[1]}, 2)
    if not _resolved_public(host):
        return emit({"ok": False, "action": action, "url": url,
                     "verb": verb, "host": host,
                     "error_code": "PRIVATE_RESOLUTION",
                     "error": "host resolves to a non-public address; blocked"}, 2)
    browser = _headless_chrome()
    if not browser:
        return emit({"ok": False, "action": action,
                     "error": "no Chromium-family browser on this desktop"}, 1)
    # Free port for CDP.
    probe = socket.socket()
    probe.bind(("127.0.0.1", 0))
    port = probe.getsockname()[1]
    probe.close()
    os.makedirs(HEADLESS_PROFILE_DIR, exist_ok=True)
    argv = [browser, "--headless=new", "--no-sandbox", "--disable-gpu",
            "--disable-dev-shm-usage", "--no-first-run",
            "--no-default-browser-check", "--password-store=basic",
            "--user-data-dir=" + HEADLESS_PROFILE_DIR,
            "--remote-debugging-port=%d" % port,
            "--window-size=1280,800", "about:blank"]
    log = open(BROWSER_LOG_PATH, "ab")
    proc = subprocess.Popen(argv, stdout=log, stderr=log,
                            start_new_session=True)
    cdp = None
    try:
        # Wait for CDP, grab the page target.
        ws_url = None
        deadline = time.time() + 20
        while time.time() < deadline:
            if proc.poll() is not None:
                return emit({"ok": False, "action": action, "browser": browser,
                             "error": "headless chrome died on launch",
                             "exit_code": proc.returncode,
                             "log": BROWSER_LOG_PATH}, 1)
            try:
                with urllib.request.urlopen(
                        "http://127.0.0.1:%d/json/list" % port, timeout=2) as r:
                    targets = json.loads(r.read().decode())
                for t in targets:
                    if t.get("type") == "page" and t.get("webSocketDebuggerUrl"):
                        ws_url = t["webSocketDebuggerUrl"]
                        break
                if ws_url:
                    break
            except Exception:
                time.sleep(0.4)
        if not ws_url:
            return emit({"ok": False, "action": action, "browser": browser,
                         "error": "CDP endpoint never came up"}, 1)
        cdp = _CdpWs(ws_url)
        cdp.call("Page.enable")
        try:
            cdp.call("Network.enable")
        except Exception:
            pass  # status then reports null, labeled in the verdict
        nav = cdp.call("Page.navigate", {"url": url})
        # Verify load honestly (battery 2026-12-15): a Chrome error
        # interstitial (NXDOMAIN etc.) has a title and body text but
        # is NOT a load — fail with the net error code, no screenshot.
        # An SPA must settle (body text present + stable) before the
        # screenshot, or Watch files a blank frame as evidence.
        page, settled = _wait_page_settled(cdp, timeout=30)
        title, text = page.get("t", ""), page.get("x", "")
        error_code = _net_error_code(page)
        if (not error_code and not settled and isinstance(nav, dict)
                and nav.get("errorText")):
            import re as _re
            m = _re.search(r"(DNS_PROBE_FINISHED_[A-Z_]+|ERR_[A-Z][A-Z_]+)",
                           str(nav.get("errorText")))
            error_code = m.group(1) if m else str(nav.get("errorText"))[:80]
        if error_code:
            return emit({"ok": False, "action": action, "url": url,
                         "browser": browser, "verb": verb,
                         "error": "page load failed: " + error_code,
                         "error_code": error_code, "title": title}, 1)
        # Redirect landing must stay public https (HIGH-1): a page
        # that redirects to http, a private address, or a non-web
        # scheme is a failure with no text/screenshot evidence.
        landed_url = page.get("u") or url
        landed_host = _url_host(landed_url)
        if _url_guard(landed_url) or not _resolved_public(landed_host):
            return emit({"ok": False, "action": action, "url": url,
                         "browser": browser, "verb": verb,
                         "error_code": "REDIRECT_BLOCKED",
                         "landed_host": landed_host,
                         "error": "page redirected to a blocked address; not counted as loaded"}, 1)
        http_status = _document_http_status(getattr(cdp, "events", []))
        if http_status is not None and http_status >= 400:
            return emit({"ok": False, "action": action, "url": url,
                         "browser": browser, "verb": verb,
                         "error_code": "HTTP_ERROR",
                         "http_status": http_status, "title": title,
                         "error": "page returned HTTP %d; not counted as loaded" % http_status}, 1)
        if not (title or text.strip()):
            return emit({"ok": False, "action": action, "url": url,
                         "browser": browser,
                         "error": "page did not load (no title/text)"}, 1)
        if _blank_unsettled(settled, text):
            return emit({"ok": False, "action": action, "url": url,
                         "browser": browser, "verb": verb,
                         "error_code": "BLANK_UNSETTLED",
                         "settled": False, "title": title,
                         "http_status": http_status,
                         "error": "page did not settle and has no body text (blank or title-only); not counted as loaded"}, 1)
        acted = None
        type_verified = None
        if verb in ("click", "type"):
            if len(args) < 3:
                return emit({"ok": False, "action": action, "verb": verb, "error": "selector required"}, 2)
            # The gate binds the LANDED host, not just the requested
            # one: an allowlisted page redirecting to a sign-in or
            # unlisted host must not become a typing/clicking lane.
            denial = _act_denial(landed_host, verb, policy)
            if denial:
                return emit({"ok": False, "action": action, "url": url,
                             "browser": browser, "verb": verb,
                             "host": landed_host,
                             "error_code": denial[0],
                             "error": denial[1]}, 2)
            selector = args[2]
            if verb == "click":
                expr = ("(()=>{const el=document.querySelector(%s);"
                        "if(!el)return 'NOT_FOUND';el.scrollIntoView();"
                        "el.click();return 'CLICKED';})()"
                        % json.dumps(selector))
            else:
                value = " ".join(args[3:])
                # Readback is verified IN the page: the field value
                # itself never returns to the CLI, is never logged
                # or emitted — only whether it contains the typed
                # text (HIGH-1 false-success fix).
                expr = ("(()=>{const el=document.querySelector(%s);"
                        "if(!el)return 'NOT_FOUND';el.focus();"
                        "const want=%s;"
                        "if(el.value!==undefined){el.value=want;}"
                        "else{el.textContent=want;}"
                        "el.dispatchEvent(new Event('input',{bubbles:true}));"
                        "el.dispatchEvent(new Event('change',{bubbles:true}));"
                        "const got=(el.value!==undefined?String(el.value):(el.innerText||el.textContent||''));"
                        "return got.includes(want)?'TYPED_VERIFIED':'TYPED_UNVERIFIED';})()"
                        % (json.dumps(selector), json.dumps(value)))
            events_since = len(getattr(cdp, "events", []))
            res = cdp.call("Runtime.evaluate",
                           {"expression": expr, "returnByValue": True})
            acted = (res.get("result") or {}).get("value")
            if acted in (None, "NOT_FOUND"):
                return emit({"ok": False, "action": action, "url": url,
                             "browser": browser, "verb": verb,
                             "error": "selector not found: " + selector}, 1)
            if verb == "type":
                type_verified = acted == "TYPED_VERIFIED"
                if not type_verified:
                    return emit({"ok": False, "action": action, "url": url,
                                 "browser": browser, "verb": verb,
                                 "error_code": "TYPE_UNVERIFIED",
                                 "type_verified": False,
                                 "error": "typed text did not land in the field (readback mismatch); not counted as typed"}, 1)
            # The action may navigate (possibly to an error page) or
            # re-render an SPA: settle again before evidence, and a
            # net-error landing is an honest failure, not a success.
            page, settled = _wait_page_settled(cdp, timeout=15)
            error_code = _net_error_code(page)
            if error_code:
                return emit({"ok": False, "action": action, "url": url,
                             "browser": browser, "verb": verb,
                             "error": "page load failed after " + verb + ": " + error_code,
                             "error_code": error_code}, 1)
            landed_url = page.get("u") or url
            if _url_guard(landed_url) or not _resolved_public(
                    _url_host(landed_url)):
                return emit({"ok": False, "action": action, "url": url,
                             "browser": browser, "verb": verb,
                             "acted": acted,
                             "error_code": "REDIRECT_BLOCKED",
                             "landed_host": _url_host(landed_url),
                             "error": verb + " landed on a blocked address; not counted as success"}, 1)
            act_status = _document_http_status(
                getattr(cdp, "events", []), since=events_since)
            if act_status is not None:
                http_status = act_status
            if http_status is not None and http_status >= 400 and \
                    act_status is not None:
                return emit({"ok": False, "action": action, "url": url,
                             "browser": browser, "verb": verb,
                             "acted": acted,
                             "error_code": "HTTP_ERROR",
                             "http_status": http_status,
                             "error": verb + " landed on HTTP %d; not counted as success" % http_status}, 1)
            if _blank_unsettled(settled, page.get("x", "")):
                return emit({"ok": False, "action": action, "url": url,
                             "browser": browser, "verb": verb,
                             "acted": acted, "settled": False,
                             "error_code": "BLANK_UNSETTLED",
                             "http_status": http_status,
                             "error": verb + " ran but the landing page is blank/unsettled; not counted as success"}, 1)
            title, text = page.get("t", title), page.get("x", text)
            url = page.get("u", url)
        elif verb == "text" and len(args) > 2:
            res = cdp.call("Runtime.evaluate", {
                "expression": "(()=>{const el=document.querySelector(%s);"
                              "return el?el.innerText.slice(0,4000):'NOT_FOUND';})()"
                              % json.dumps(args[2]),
                "returnByValue": True})
            text = (res.get("result") or {}).get("value") or ""
            if text == "NOT_FOUND":
                return emit({"ok": False, "action": action,
                             "error": "selector not found: " + args[2]}, 1)
        # Screenshot -> Watch evidence. Verify real bytes.
        import base64 as _b64
        shot = cdp.call("Page.captureScreenshot", {"format": "png"}, timeout=30)
        raw = _b64.b64decode(shot.get("data") or "")
        if len(raw) < 3000 or raw[:4] != b"\\x89PNG":
            return emit({"ok": False, "action": action, "url": url,
                         "browser": browser,
                         "error": "screenshot verification failed",
                         "bytes": len(raw)}, 1)
        os.makedirs(SHOT_DIR, exist_ok=True)
        shot_path = os.path.join(SHOT_DIR, "web-%d.png" % int(time.time() * 1000))
        with open(shot_path, "wb") as fh:
            fh.write(raw)
        return emit({"ok": True, "action": action, "url": url,
                     "browser": browser, "headless": True,
                     "settled": settled, "http_status": http_status,
                     "title": title, "text_excerpt": text.strip()[:2000],
                     "verb": verb, "acted": acted,
                     "type_verified": type_verified,
                     "screenshot": shot_path, "screenshot_bytes": len(raw),
                     "profile_dir": HEADLESS_PROFILE_DIR,
                     "next": "Read the screenshot PNG to see the page."})
    finally:
        if cdp:
            cdp.close()
        try:
            proc.terminate()
            proc.wait(timeout=5)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass


def main(argv):
    if len(argv) < 2:
        return emit({"ok": False, "error": "usage: archetype-computer.py <web-open|web-act|screenshot|move|click|double-click|right-click|drag|type|key|scroll|launch|open-url|browser-status|windows|cursor|size> [args]"}, 2)
    action = argv[1]
    args = argv[2:]
    if action in ("web-open", "web-act"):
        return web_tool(args, action)
    if action == "screenshot":
        return screenshot(args)
    if action in ("move", "click", "double-click", "right-click", "middle-click", "drag"):
        return mouse(args, action)
    if action == "type":
        text = " ".join(args)
        if not text:
            return emit({"ok": False, "error": "usage: type TEXT"}, 2)
        code, _, err = run(["xdotool", "type", "--delay", "12", "--", text], timeout=60)
        if code != 0:
            return emit({"ok": False, "action": action, "error": err or "xdotool failed"}, 1)
        return emit({"ok": True, "action": action, "chars": len(text),
                     "next": "Screenshot to verify the text landed where you intended."})
    if action == "key":
        if not args:
            return emit({"ok": False, "error": "usage: key COMBO (e.g. ctrl+l, Return, Tab)"}, 2)
        code, _, err = xdotool("key", args[0])
        if code != 0:
            return emit({"ok": False, "action": action, "error": err or "xdotool failed"}, 1)
        time.sleep(0.35)
        return emit({"ok": True, "action": action, "key": args[0],
                     "next": "Screenshot to verify the result."})
    if action == "scroll":
        direction = args[0] if args else "down"
        amount = 5
        if len(args) > 1:
            try:
                amount = max(1, min(50, int(args[1])))
            except ValueError:
                pass
        button = "4" if direction == "up" else "5"
        code, _, err = xdotool("click", "--repeat", str(amount), button)
        if code != 0:
            return emit({"ok": False, "action": action, "error": err or "xdotool failed"}, 1)
        time.sleep(0.35)
        return emit({"ok": True, "action": action, "direction": direction, "amount": amount,
                     "next": "Screenshot to verify the result."})
    if action == "launch":
        if not args:
            return emit({"ok": False, "error": "usage: launch APP [args...]"}, 2)
        try:
            subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                             start_new_session=True)
        except FileNotFoundError:
            return emit({"ok": False, "action": action, "error": args[0] + " is not installed on this desktop"}, 1)
        time.sleep(1.5)
        return emit({"ok": True, "action": action, "app": args[0],
                     "next": "Screenshot to see the app window."})
    if action == "browser-status":
        # sandbox-computer-v2: report honestly which browser this desktop
        # actually has, so Watch/labels never claim Chromium on a
        # Firefox-only template.
        import shutil
        found = [b for b in BROWSER_CANDIDATES if shutil.which(b)]
        versions = {}
        for b in found:
            if b == "xdg-open":
                continue
            code, out, err = run([b, "--version"], timeout=15)
            versions[b] = (out or err or ("exit " + str(code)))[:120]
        return emit({"ok": True, "action": action, "browsers": found,
                     "preferred": found[0] if found else None,
                     "versions": versions,
                     "profile_dir": BROWSER_PROFILE_DIR,
                     "profile_exists": os.path.isdir(BROWSER_PROFILE_DIR)})
    if action == "open-url":
        if not args:
            return emit({"ok": False, "error": "usage: open-url URL"}, 2)
        url = args[0]
        # sandbox-computer-v3: Chromium-family first, persistent profile,
        # container-safe flags, and an ALIVE check — a browser that dies
        # on launch (missing --no-sandbox, broken profile) must fall
        # through to the next candidate with its stderr logged, never
        # report ok over an empty desktop. Firefox/xdg-open only as
        # labeled fallback.
        import shutil
        attempts = []
        for browser in BROWSER_CANDIDATES:
            if not shutil.which(browser):
                continue
            argv_try = browser_argv(browser, url)
            try:
                log = open(BROWSER_LOG_PATH, "ab")
                proc = subprocess.Popen(argv_try, stdout=log, stderr=log,
                                        start_new_session=True)
            except (FileNotFoundError, OSError) as exc:
                attempts.append({"browser": browser, "error": str(exc)[:200]})
                continue
            time.sleep(2.5)
            handed_off = False
            if proc.poll() is not None and proc.returncode == 0 and browser in CHROMIUM_FAMILY:
                # A second open-url hands the URL to the already-running
                # Chrome instance (same profile) and exits 0 — that is
                # success, not death. Verify a profile process exists.
                code, out, _ = run(["pgrep", "-f", BROWSER_PROFILE_DIR], timeout=10)
                handed_off = code == 0 and bool(out.strip())
            if proc.poll() is None or handed_off:
                return emit({"ok": True, "action": action, "url": url, "browser": browser,
                             "pid": proc.pid, "alive": True,
                             "profile_dir": BROWSER_PROFILE_DIR if browser != "xdg-open" else None,
                             "attempts": attempts,
                             "next": "Screenshot to see the page. Prefer WebFetch/API tools when a screen is not needed."})
            attempts.append({"browser": browser, "exit_code": proc.returncode,
                             "log": BROWSER_LOG_PATH})
        return emit({"ok": False, "action": action,
                     "error": "no browser stayed alive on this desktop",
                     "attempts": attempts}, 1)
    if action == "windows":
        code, out, err = run(["wmctrl", "-l"])
        if code != 0:
            code, out, err = xdotool("search", "--onlyvisible", "--name", ".*", "getwindowname", "%@")
        if code != 0:
            return emit({"ok": False, "action": action, "error": err or "window list unavailable"}, 1)
        return emit({"ok": True, "action": action,
                     "windows": [line for line in out.splitlines() if line.strip()]})
    if action == "cursor":
        code, out, err = xdotool("getmouselocation", "--shell")
        if code != 0:
            return emit({"ok": False, "action": action, "error": err or "xdotool failed"}, 1)
        pos = {}
        for line in out.splitlines():
            if "=" in line:
                k, v = line.split("=", 1)
                pos[k.strip().lower()] = v.strip()
        return emit({"ok": True, "action": action, "cursor": pos})
    if action == "size":
        size = screen_size()
        if not size:
            return emit({"ok": False, "action": action, "error": "could not read display geometry"}, 1)
        return emit({"ok": True, "action": action, "width": size[0], "height": size[1]})
    return emit({"ok": False, "error": "unknown action: " + action}, 2)


if __name__ == "__main__":
    sys.exit(main(sys.argv))
'''

# The runner program, written into the sandbox at session setup. It is kept
# as a source string so server.py stays a single deployable file; the local
# stub test extracts this constant and runs it against a fake `claude`.
SESSION_RUNNER_PY = '''#!/usr/bin/env python3
# Session runner: bridges inbox files <-> a long-lived Claude Code process
# speaking stream-json on stdin/stdout. Pure stdlib. See server.py for the
# protocol description. Never logs secrets; provider keys arrive via the
# process environment only.
import base64
import json
import os
import re
import subprocess
import sys
import threading
import time

SESSION_DIR = os.path.dirname(os.path.abspath(__file__))
INBOX_DIR = os.path.join(SESSION_DIR, "inbox")
EVENTS_PATH = os.path.join(SESSION_DIR, "events.jsonl")
LOG_PATH = os.path.join(SESSION_DIR, "session.log")
WORK_DIR = os.path.dirname(SESSION_DIR)

_events_lock = threading.Lock()
_stdin_lock = threading.Lock()
_pending = {}  # control request_id -> the original can_use_tool request
# Liveness state (Muse-like harness, 2026-12-13). Before this, a
# turn whose model call hung or retried produced NO events at all:
# the thread and the desktop sat silent and the user could not tell
# working from dead. Now every silence is narrated: provider retries
# and stderr surface as status events, and a heartbeat names how
# long the turn has waited since its last real activity.
_ready = threading.Event()  # set when Claude Code's init event lands
_turn_started_at = None  # monotonic time the open turn began
_last_activity_at = time.monotonic()  # last non-heartbeat event
_last_stderr = []  # bounded tail, for the exit error message
HEARTBEAT_AFTER_SECONDS = 20


def _brief(name, inp):
    if not isinstance(inp, dict):
        inp = {}
    if name == "Bash":
        text = inp.get("command") or inp.get("description") or ""
    elif inp.get("file_path"):
        text = inp["file_path"]
    elif inp.get("path"):
        text = inp["path"]
    elif inp.get("pattern"):
        text = inp["pattern"]
    else:
        text = json.dumps(inp, default=str)
    text = " ".join(str(text).split())
    return text[:200]


def _bound(value, depth=0):
    # Bound a tool input for the event log: strings capped, containers
    # capped in breadth and depth. The full shape survives for ordinary
    # inputs (the app renders diffs from Edit's old/new strings); a
    # pathological payload degrades instead of bloating events.jsonl.
    if isinstance(value, str):
        return value[:8000]
    if depth >= 6:
        return "..."
    if isinstance(value, dict):
        return {str(k): _bound(v, depth + 1) for k, v in list(value.items())[:50]}
    if isinstance(value, list):
        return [_bound(v, depth + 1) for v in value[:50]]
    return value


def _result_text(content):
    # Flatten a tool_result content payload (a string, or content
    # blocks) to bounded plain text for the event log.
    if isinstance(content, str):
        return content[:8000]
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text") or ""))
            elif isinstance(block, dict):
                parts.append("[" + str(block.get("type") or "content") + " omitted]")
        return "\\n".join(parts)[:8000]
    return ""


def _human(event):
    kind = event.get("kind")
    if kind == "ready":
        return "[session] Claude Code is ready"
    if kind == "turn_started":
        return "[session] turn started"
    if kind == "text":
        return event.get("text", "")
    if kind == "tool":
        return "[tool] " + event.get("name", "tool") + " " + event.get("summary", "")
    if kind == "tool_result":
        return "[result] " + ("error " if event.get("is_error") else "") + event.get("content", "")[:200]
    if kind == "thinking":
        return "[thinking] " + event.get("text", "")[:200]
    if kind == "question":
        return "[question] " + event.get("text", "")
    if kind == "turn_done":
        cost = event.get("cost_usd")
        suffix = " - $" + format(cost, ".4f") if isinstance(cost, (int, float)) else ""
        return "[session] turn finished" + suffix
    if kind == "error":
        return "[error] " + str(event.get("error", ""))
    if kind == "status":
        return "[status] " + str(event.get("text", ""))
    return "[" + str(kind) + "]"


def emit(event):
    global _last_activity_at
    if not event.get("heartbeat"):
        _last_activity_at = time.monotonic()
    line = json.dumps(event)
    with _events_lock:
        with open(EVENTS_PATH, "a", encoding="utf-8") as fh:
            fh.write(line + "\\n")
        with open(LOG_PATH, "a", encoding="utf-8") as fh:
            fh.write(_human(event) + "\\n")


def status(text, heartbeat=False):
    event = {"kind": "status", "text": str(text)[:500]}
    if heartbeat:
        event["heartbeat"] = True
    emit(event)


_SECRET_PATTERNS = (
    re.compile(r"sk-[A-Za-z0-9_\\-]{8,}"),
    re.compile(r"(?i)(bearer|api[_-]?key|auth[_-]?token)\\s*[:=]?\\s*\\S+"),
)


def _redact(text):
    # stderr is surfaced to the thread now; provider errors must
    # never carry a key into the event log with them.
    out = str(text)
    for pattern in _SECRET_PATTERNS:
        out = pattern.sub("[redacted]", out)
    return out[:500]


def send(proc, payload):
    with _stdin_lock:
        proc.stdin.write(json.dumps(payload) + "\\n")
        proc.stdin.flush()


def grant(proc, request_id, updated_input):
    send(proc, {
        "type": "control_response",
        "response": {
            "subtype": "success",
            "request_id": request_id,
            "response": {"behavior": "allow", "updatedInput": updated_input},
        },
    })


def handle_event(proc, event):
    global _turn_started_at
    etype = event.get("type")
    if etype == "system" and event.get("subtype") == "init":
        _ready.set()
        emit({"kind": "ready", "model": event.get("model")})
    elif etype == "system":
        # Provider retries, compaction, and friends used to vanish:
        # a model call retrying for minutes looked exactly like a
        # dead agent. Narrate them.
        subtype = event.get("subtype") or "system"
        if subtype == "api_retry":
            attempt = event.get("attempt")
            max_retries = event.get("max_retries")
            delay_ms = event.get("retry_delay_ms")
            detail = "Model provider call failed; retrying"
            if attempt is not None:
                detail += " (attempt " + str(attempt)
                if max_retries is not None:
                    detail += " of " + str(max_retries)
                detail += ")"
            if isinstance(delay_ms, (int, float)) and delay_ms:
                detail += " in " + format(delay_ms / 1000, ".0f") + "s"
            if event.get("error_status"):
                detail += " — HTTP " + str(event["error_status"])
            status(detail + ".")
        elif subtype == "compact_boundary":
            status("Compacting conversation context to keep working.")
        elif subtype not in ("init",):
            status("Session update: " + str(subtype).replace("_", " ") + ".")
    elif etype == "stream_event":
        # Partial-message streaming (when the CLI emits it): the
        # first sign of life from the model ends the silence.
        inner = event.get("event") or {}
        if inner.get("type") in ("message_start", "content_block_start"):
            status("Model is responding.")
    elif etype == "control_request":
        request = event.get("request") or {}
        request_id = event.get("request_id")
        if request.get("subtype") != "can_use_tool" or not request_id:
            return
        tool_name = request.get("tool_name")
        tool_input = request.get("input") or {}
        if tool_name == "AskUserQuestion":
            questions = tool_input.get("questions") or []
            first = questions[0] if questions else {}
            options = []
            for opt in first.get("options") or []:
                if isinstance(opt, dict):
                    options.append({
                        "label": opt.get("label") or "",
                        "description": opt.get("description") or "",
                    })
            _pending[request_id] = request
            emit({
                "kind": "question",
                "id": request_id,
                "text": first.get("question") or "",
                "header": first.get("header") or "",
                "options": options,
                "questions": questions,
            })
        else:
            # Not a question: permissions are pre-granted for this session.
            grant(proc, request_id, tool_input)
    elif etype == "control_cancel_request":
        _pending.pop(event.get("request_id"), None)
    elif etype == "assistant":
        message = event.get("message") or {}
        for block in message.get("content") or []:
            if not isinstance(block, dict):
                continue
            if block.get("type") == "text" and block.get("text"):
                emit({"kind": "text", "text": block["text"]})
            elif block.get("type") == "thinking" and block.get("thinking"):
                emit({"kind": "thinking", "text": str(block["thinking"])[:4000]})
            elif block.get("type") == "tool_use":
                name = block.get("name") or "tool"
                emit({
                    "kind": "tool",
                    "id": block.get("id") or "",
                    "name": name,
                    "summary": _brief(name, block.get("input")),
                    "input": _bound(block.get("input")),
                })
    elif etype == "user":
        # Tool results ride back as user messages whose content blocks
        # are tool_result entries, keyed to the call by tool_use_id.
        message = event.get("message") or {}
        for block in message.get("content") or []:
            if not isinstance(block, dict):
                continue
            if block.get("type") == "tool_result":
                emit({
                    "kind": "tool_result",
                    "tool_use_id": block.get("tool_use_id") or "",
                    "is_error": bool(block.get("is_error")),
                    "content": _result_text(block.get("content")),
                })
    elif etype == "result":
        _turn_started_at = None
        emit({
            "kind": "turn_done",
            "cost_usd": event.get("total_cost_usd"),
            # The per-model usage rides along so the server can
            # reprice the session at the routed models' real rates
            # (see reported_cost in the server): total_cost_usd is
            # priced on Claude Code's own rate card and overstates
            # cheap routed models by orders of magnitude.
            "usage": event.get("usage"),
            "model_usage": event.get("modelUsage"),
            "duration_ms": event.get("duration_ms"),
            "is_error": bool(event.get("is_error")),
            "subtype": event.get("subtype"),
            "result": (event.get("result") or "")[:2000],
        })


def read_stdout(proc):
    try:
        for raw in proc.stdout:
            line = raw.strip()
            if not line:
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(event, dict):
                handle_event(proc, event)
    except Exception:
        pass
    detail = "Claude Code process exited"
    if _last_stderr:
        detail += ": " + " | ".join(_last_stderr[-3:])
    emit({"kind": "error", "error": detail[:1000]})


def read_stderr(proc):
    # stderr used to go to DEVNULL: auth failures, provider errors,
    # and CLI crashes were invisible and the turn just hung. Surface
    # each line as a (redacted) status event instead.
    try:
        for raw in proc.stderr:
            line = _redact(raw.strip())
            if not line:
                continue
            _last_stderr.append(line)
            del _last_stderr[:-10]
            status("Claude Code: " + line)
    except Exception:
        pass


def heartbeat_loop(proc):
    # While a turn is open and nothing real has happened for a
    # while, say so — with numbers. Heartbeats are marked so the
    # server does not mistake them for progress (its idle reaper
    # still ends a truly hung session).
    while proc.poll() is None:
        time.sleep(5)
        started = _turn_started_at
        if started is None:
            continue
        idle = time.monotonic() - _last_activity_at
        if idle >= HEARTBEAT_AFTER_SECONDS:
            status(
                "Still working — this turn has run "
                + format(time.monotonic() - started, ".0f")
                + "s; last activity "
                + format(idle, ".0f")
                + "s ago (waiting on the model or a tool).",
                heartbeat=True,
            )
            # Re-arm from this heartbeat so the next one is a full
            # interval later, without counting as real activity.
            globals()["_last_activity_at"] = time.monotonic()


def handle_answer(proc, entry):
    request_id = entry.get("question_id")
    request = _pending.pop(request_id, None)
    if request is None:
        return
    tool_input = dict(request.get("input") or {})
    questions = tool_input.get("questions") or []
    answer = entry.get("answer")
    if isinstance(answer, dict):
        answers = answer
    elif questions:
        answers = {questions[0].get("question") or "": answer}
    else:
        answers = {}
    tool_input["answers"] = answers
    grant(proc, request_id, tool_input)


def poll_inbox(proc):
    seen = set()
    while True:
        try:
            names = sorted(os.listdir(INBOX_DIR))
        except FileNotFoundError:
            names = []
        for name in names:
            if name in seen or not name.endswith(".json"):
                continue
            seen.add(name)
            try:
                with open(os.path.join(INBOX_DIR, name), encoding="utf-8") as fh:
                    entry = json.load(fh)
            except Exception:
                continue
            if not isinstance(entry, dict):
                continue
            if entry.get("type") == "user_message":
                # Hold the first message until Claude Code has
                # actually initialized (bounded): sending into a
                # half-started process made "turn started" precede
                # "ready" and hid where the wait really was.
                if not _ready.is_set():
                    status("Starting the agent — waiting for Claude Code to initialize.")
                    _ready.wait(timeout=120)
                globals()["_turn_started_at"] = time.monotonic()
                emit({"kind": "turn_started"})
                blocks = [{"type": "text", "text": entry.get("text") or ""}]
                # Attachments the server placed in the session's
                # attachments folder (Build 3): an image becomes an
                # image content block the model can actually see;
                # any other file is named by its path so the agent
                # can open it with its tools. A file that cannot be
                # read is reported in the message, never silently
                # dropped.
                file_notes = []
                for att in entry.get("attachments") or []:
                    if not isinstance(att, dict):
                        continue
                    path = att.get("path") or ""
                    media = att.get("media_type") or ""
                    att_name = att.get("name") or "attachment"
                    if media.startswith("image/") and path:
                        try:
                            with open(path, "rb") as fh:
                                encoded = base64.b64encode(fh.read()).decode("ascii")
                            blocks.append({
                                "type": "image",
                                "source": {"type": "base64", "media_type": media, "data": encoded},
                            })
                        except Exception:
                            blocks.append({
                                "type": "text",
                                "text": f"[An attached image ({att_name}) could not be read from the attachments folder.]",
                            })
                    elif path:
                        file_notes.append(f"- {att_name}: {path}")
                if file_notes:
                    blocks.append({
                        "type": "text",
                        "text": (
                            "The user attached files, saved on this computer:\\n"
                            + "\\n".join(file_notes)
                            + "\\nOpen them with your tools when they are relevant. Audio files arrive the same way: you cannot listen to them directly, but you can inspect or process them with command-line tools."
                        ),
                    })
                send(proc, {
                    "type": "user",
                    "message": {
                        "role": "user",
                        "content": blocks,
                    },
                })
            elif entry.get("type") == "answer":
                handle_answer(proc, entry)
        time.sleep(0.4)


def main():
    os.makedirs(INBOX_DIR, exist_ok=True)
    os.makedirs(os.path.join(SESSION_DIR, "attachments"), exist_ok=True)
    local_bin = os.path.expanduser("~/.local/bin")
    os.environ["PATH"] = local_bin + os.pathsep + os.environ.get("PATH", "")
    cmd = [
        "claude", "-p",
        "--input-format", "stream-json",
        "--output-format", "stream-json",
        "--verbose", "--dangerously-skip-permissions",
    ]
    if len(sys.argv) > 2 and sys.argv[1] == "--model":
        cmd += ["--model", sys.argv[2]]
    harness_prompt = os.environ.get("ARCHETYPE_HARNESS_PROMPT", "").strip()
    if harness_prompt:
        cmd += ["--append-system-prompt", harness_prompt]
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
        cwd=WORK_DIR,
    )
    status("Starting Claude Code on this computer.")
    reader = threading.Thread(target=read_stdout, args=(proc,), daemon=True)
    reader.start()
    err_reader = threading.Thread(target=read_stderr, args=(proc,), daemon=True)
    err_reader.start()
    heartbeat = threading.Thread(target=heartbeat_loop, args=(proc,), daemon=True)
    heartbeat.start()
    poller = threading.Thread(target=poll_inbox, args=(proc,), daemon=True)
    poller.start()
    proc.wait()


if __name__ == "__main__":
    main()
'''

# The runtime bridge CLI, written into the sandbox at runtime-session
# setup (Agentic Runtime V1, Phase 1). The agent runs it like any
# other tool. It reads the run's capability token and the app URL
# from the session environment and calls the app's tool bridge
# (POST /api/runtime/tool with the x-run-token header), printing the
# JSON result. The token is a scoped capability — one run, one
# organization, expiring — not a provider key or a sandbox
# credential; the CLI never prints it.
#
# Input ergonomics (acceptance round 2, 2026-12-01): the original
# form — `archetype-bridge.py <op> '<json input>'` — made the agent
# shell-quote a JSON document on every call, and a weaker model
# failed at exactly that, repeatedly, without ever landing a call.
# The CLI now accepts the JSON on stdin (`<op> --stdin`, taught with
# a heredoc in the runtime brief) or from a file (`<op> @input.json`)
# so no quoting is ever required; the inline form still works. And
# when input cannot be parsed, the error answers with the correct
# invocation shape and a minimal example for that op, so the next
# attempt is a copy of a working call rather than another guess.
RUNTIME_BRIDGE_CLI_PY = '''#!/usr/bin/env python3
import json
import os
import sys
import urllib.error
import urllib.request

OPS = [
    "createAgent", "updateAgent", "createTask", "updateTask",
    "listEntities", "getEntity", "writeStep", "completeRun", "failRun",
]

EXAMPLES = {
    "createAgent": {"name": "<agent name>", "role": "<what the agent does>"},
    "updateAgent": {"id": "<agent id>", "instructions": "<new instructions>"},
    "createTask": {"title": "<task title>", "owner": "<who is responsible>", "owner_type": "ai"},
    "updateTask": {"id": "<task id>", "status": "complete"},
    "listEntities": {"entity": "Task"},
    "getEntity": {"entity": "Task", "id": "<record id>"},
    "writeStep": {"title": "<step title>"},
    "completeRun": {"result_summary": "<what was done and how it was checked>"},
    "failRun": {"reason": "<why the run cannot finish>"},
}


def usage_for(op):
    return (
        "python3 archetype-bridge.py %s --stdin  (send the JSON on stdin, e.g. with a heredoc) "
        "or: python3 archetype-bridge.py %s @input.json  (the JSON in a file)" % (op, op)
    )


def fail(message, op=None):
    payload = {"ok": False, "error": message}
    if op in EXAMPLES:
        payload["usage"] = usage_for(op)
        payload["example_input"] = EXAMPLES[op]
    print(json.dumps(payload))
    return 2


def read_input(argv):
    # (raw_text, error) — the JSON arrives inline (the original
    # form), on stdin (--stdin), or from a file (@path). Stdin and
    # file exist so the JSON never has to survive shell quoting.
    if len(argv) < 3:
        return "{}", None
    arg = argv[2]
    if arg == "--stdin":
        return sys.stdin.read(), None
    if arg.startswith("@"):
        try:
            with open(arg[1:], "r", encoding="utf-8") as handle:
                return handle.read(), None
        except Exception as exc:
            return None, "could not read the input file %s: %s" % (arg[1:], exc)
    return arg, None


def main(argv):
    app_url = os.environ.get("ARCHETYPE_APP_URL", "").rstrip("/")
    token = os.environ.get("ARCHETYPE_RUN_TOKEN", "")
    if not app_url or not token:
        print(json.dumps({"ok": False, "error": "ARCHETYPE_APP_URL / ARCHETYPE_RUN_TOKEN are not set in this session."}))
        return 2
    if len(argv) < 2 or argv[1] not in OPS:
        print(json.dumps({"ok": False, "error": "unknown operation — usage: archetype-bridge.py <op> --stdin (JSON on stdin) or archetype-bridge.py <op> @input.json", "ops": OPS, "help": "createTask and updateTask accept the assignment fields owner (who is responsible) and owner_type: 'human' or 'ai'"}))
        return 2
    op = argv[1]
    raw, read_error = read_input(argv)
    if read_error:
        return fail(read_error, op)
    try:
        data = json.loads(raw)
    except Exception:
        return fail("the input was not valid JSON — do not wrap JSON in quotes on the command line; pass it on stdin or from a file instead", op)
    body = json.dumps({"op": op, "input": data}).encode()
    req = urllib.request.Request(app_url + "/api/runtime/tool", data=body, method="POST")
    req.add_header("content-type", "application/json")
    # A named User-Agent is required: the app's edge blocks
    # urllib's default one with HTTP 403 (the acceptance run had
    # to diagnose that itself before its first call landed).
    req.add_header("user-agent", "ArchetypeBridge/1.0")
    req.add_header("x-run-token", token)
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            payload = json.loads(resp.read().decode() or "{}")
    except urllib.error.HTTPError as exc:
        try:
            payload = json.loads(exc.read().decode() or "{}")
        except Exception:
            payload = {"ok": False, "error": "bridge HTTP %d" % exc.code}
    except Exception as exc:
        print(json.dumps({"ok": False, "error": "bridge unreachable: %s" % exc}))
        return 1
    print(json.dumps(payload))
    return 0 if payload.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
'''

# session_id -> session dict. Worker/sync code mutates sessions;
# _sessions_lock guards the store, each session's "_lock" guards its events.
agent_sessions = {}
_sessions_lock = threading.Lock()
_session_semaphore = asyncio.Semaphore(MAX_CONCURRENT_SESSIONS)


class SessionCreateRequest(BaseModel):
    provider: str | None = None
    model: str | None = None
    # HIGH-1: {act_hosts, sign_in_hosts}; omitted = act denied.
    browser_policy: BrowserPolicyIn | None = None


class SessionAttachmentIn(BaseModel):
    # One composer attachment descriptor (Build 3): the app's file
    # store URL plus the name/MIME the thread renders. The server
    # fetches the bytes itself and places them in the sandbox; the
    # descriptor never carries bytes.
    name: str
    url: str
    mime_type: str | None = None
    kind: str | None = None


class SessionMessageRequest(BaseModel):
    text: str
    attachments: list[SessionAttachmentIn] | None = None
    mentions: list[dict] | None = None


class SessionAnswerRequest(BaseModel):
    question_id: str
    answer: str


class SessionHarvestRequest(BaseModel):
    path: str


class SessionTakeoverRequest(BaseModel):
    # "start" when the human takes the desktop, "end" on hand-back.
    phase: str


def _session_append_event(session, event):
    with session["_lock"]:
        session["events"].append(event)


def _cancel_session_timer(session, key):
    timer = session.get(key)
    if timer is not None:
        timer.cancel()
        session[key] = None


def _freeze_session_active_time(session):
    started = session.get("_active_started_at")
    if started is not None:
        session["_active_seconds"] = session.get("_active_seconds", 0.0) + max(
            0.0, time.time() - started
        )
        session["_active_started_at"] = None


def _session_active_seconds(session):
    total = session.get("_active_seconds", 0.0)
    started = session.get("_active_started_at")
    if started is not None:
        total += max(0.0, time.time() - started)
    return round(float(total), 3)


def _release_session_slot(session):
    if session.get("_slot_released"):
        return
    session["_slot_released"] = True
    loop = session.get("_loop")
    if loop is not None:
        loop.call_soon_threadsafe(_session_semaphore.release)


def _schedule_session_pause(session):
    _cancel_session_timer(session, "_pause_timer")
    if session["status"] in ("starting", "working", "paused", "ended", "error"):
        return
    timer = threading.Timer(
        SESSION_PAUSE_GRACE_SECONDS, _pause_session, args=(session,)
    )
    timer.daemon = True
    session["_pause_timer"] = timer
    timer.start()


def _ingest_runner_event(session, event):
    """Fold one runner event into the session record (status, pending
    question, totals) and append it to the thread."""
    if not isinstance(event, dict) or not isinstance(event.get("kind"), str):
        return
    kind = event["kind"]
    # Replay (durability reattach): folding history back into the
    # record must not re-fire side effects — no fresh screenshots of
    # today's screen for yesterday's steps, no artifact re-harvest,
    # no pause/kill timers from stale events.
    replaying = bool(session.get("_replaying"))
    # Any runner event is agent activity: a long turn that keeps
    # producing events is not idle, however long it runs. Heartbeat
    # status events are the exception — they narrate a silence, they
    # are not progress, and counting them would let a hung turn
    # dodge the idle reaper forever.
    if not event.get("heartbeat"):
        session["last_activity_at"] = time.time()
    # Step screenshots (Build 4): a trigger tool call arms a capture
    # for its result; the completed result event carries the marker
    # and the bytes are cached under the seq this event is about to
    # occupy. The capture runs BEFORE the append so a slow or failed
    # screenshot can never lose the event itself — and it is wrapped
    # so it can never raise into ingestion.
    # Headless web-open/web-act (Leg 2): armed separately in
    # _web_pending with host+verb only (never the URL, selector, or
    # typed text). Their result's evidence is the CLI-filed PNG —
    # never a desktop capture. The result also feeds the browser
    # audit event + browser_seconds/browser_actions aggregates.
    # Web arming runs during replay too, so a restart rebuilds the
    # aggregates and re-emits audit events at the same stream
    # positions (seq stability); only the screenshot read is skipped
    # on replay, exactly like desktop captures.
    browser_audit = None
    if kind == "tool":
        tool_id = event.get("id")
        web = _web_action_from_tool(event.get("name"), event.get("input"))
        if web is not None and isinstance(tool_id, str) and tool_id:
            web["armed_at"] = time.time()
            session.setdefault("_web_pending", {})[tool_id] = web
        elif not replaying and _is_computer_action(event.get("name"), event.get("input")):
            if isinstance(tool_id, str) and tool_id:
                session.setdefault("_shot_pending", {})[tool_id] = True
    elif kind == "tool_result":
        tool_id = event.get("tool_use_id")
        web_pending = session.get("_web_pending") or {}
        web = web_pending.pop(tool_id, None) if isinstance(tool_id, str) else None
        if web is not None:
            cli = _parse_cli_json(event.get("content"))
            ok = isinstance(cli, dict) and cli.get("ok") is True and not event.get("is_error")
            elapsed_ms = _bounded_elapsed_ms((cli or {}).get("elapsed_ms"))
            if elapsed_ms is None and not replaying:
                elapsed_ms = _bounded_elapsed_ms(
                    (time.time() - float(web.get("armed_at") or time.time())) * 1000
                )
            host = _host_from_url((cli or {}).get("url")) or web.get("host")
            verb = (cli or {}).get("verb")
            if verb not in _WEB_VERBS:
                verb = web.get("verb") or "act"
            # Cost: a labeled subset of active_seconds, accumulated
            # here and emitted on status/end for the app to stamp on
            # the existing computer-final row (never priced twice).
            session["_browser_actions"] = int(session.get("_browser_actions") or 0) + 1
            if elapsed_ms is not None:
                session["_browser_seconds"] = (
                    float(session.get("_browser_seconds") or 0.0) + elapsed_ms / 1000.0
                )
            # Audit: host + verb + elapsed only. Never the URL (its
            # query may carry tokens), never typed text/passwords,
            # never page content.
            browser_audit = {
                "kind": "browser_audit",
                "host": host,
                "verb": verb,
                "elapsed_ms": elapsed_ms,
                "ok": bool(ok),
            }
            denial = (cli or {}).get("error_code")
            if denial in ("HOST_NOT_ALLOWLISTED", "SIGN_IN_HUMAN_ONLY"):
                browser_audit["denied"] = denial
            if ok and not replaying:
                try:
                    marker = _capture_headless_screenshot(
                        session, len(session["events"]), cli, fallback_host=host
                    )
                except Exception:
                    marker = None
                if marker:
                    event["screenshot"] = marker
            # No marker on any failure — and no desktop fallback.
        else:
            pending = session.get("_shot_pending") or {}
            if isinstance(tool_id, str) and tool_id and pending.pop(tool_id, None):
                try:
                    marker = _capture_step_screenshot(session, len(session["events"]))
                except Exception:
                    marker = None
                if marker:
                    event["screenshot"] = marker
    # Session artifacts (Build A): a file-producing tool call's path
    # joins this turn's write list, and every workdir path the
    # turn's prose or a tool's input text points at joins its
    # reference list; at turn_done the candidates are harvested
    # into the artifact cache BEFORE the append, so the turn_done
    # event itself carries the harvest markers — the same
    # discipline as screenshots: the harvest can never lose the
    # event, and it is wrapped so it can never raise into ingestion.
    if kind == "tool":
        tool_input = event.get("input")
        if isinstance(tool_input, dict):
            if event.get("name") in ("Write", "Edit", "MultiEdit", "NotebookEdit"):
                file_path = tool_input.get("file_path") or tool_input.get("notebook_path")
                if isinstance(file_path, str) and file_path:
                    session.setdefault("_turn_writes", []).append(file_path)
            try:
                input_text = json.dumps(tool_input)
            except (TypeError, ValueError):
                input_text = ""
            for ref in _referenced_work_paths(input_text):
                session.setdefault("_turn_refs", []).append(ref)
    elif kind == "text":
        for ref in _referenced_work_paths(event.get("text")):
            session.setdefault("_turn_refs", []).append(ref)
    elif kind == "turn_done" and not replaying:
        try:
            artifact_markers = _harvest_turn_artifacts(session)
        except Exception:
            artifact_markers = []
        if artifact_markers:
            event["artifacts"] = artifact_markers
        # Reprice the STORED event, not just the totals: the app
        # derives per-turn cost stamps from the event stream's
        # cost_usd, so a totals-only fix would leave every turn
        # stamp overstated. Claude Code's raw figure is kept on
        # the event under its own name for audit.
        _repriced, _basis = reported_cost(event)
        if _repriced is not None and _basis == "model_rates":
            if isinstance(event.get("cost_usd"), (int, float)):
                event["claude_code_cost_usd"] = event["cost_usd"]
            event["cost_usd"] = _repriced
            event["cost_basis"] = _basis
    _session_append_event(session, event)
    if browser_audit is not None:
        # Natural next seq after the tool_result it audits; the
        # bridge persists it like any stream event.
        _session_append_event(session, browser_audit)
    if kind == "ready":
        if session["status"] == "starting":
            has_open_turn = any(
                e.get("kind") == "user_message" for e in session["events"]
            )
            session["status"] = "working" if has_open_turn else "waiting"
            if not has_open_turn and not replaying:
                _schedule_session_pause(session)
    elif kind == "turn_started":
        session["status"] = "working"
        _cancel_session_timer(session, "_pause_timer")
    elif kind == "question":
        session["pending_question"] = {
            "id": event.get("id"),
            "text": event.get("text") or "",
            "header": event.get("header") or "",
            "options": event.get("options") or [],
        }
        if session["status"] != "ended":
            session["status"] = "waiting"
        if not replaying:
            _schedule_session_pause(session)
    elif kind == "turn_done":
        # Both cost figures in stream-json are cumulative for the
        # Claude session, so the latest value wins rather than a
        # sum. The reported figure is repriced from the per-model
        # usage at the routed models' real rates when computable
        # (reported_cost): Claude Code's own total prices every
        # model on its premium rate card and overstates cheap
        # routed models ~100-300x. cost_basis records which figure
        # the meter shows.
        session["totals"]["turns"] += 1
        cost, basis = reported_cost(event)
        if cost is not None:
            session["totals"]["cost_usd"] = cost
            session["totals"]["cost_reported"] = True
            session["totals"]["cost_basis"] = basis
        session["pending_question"] = None
        if session["status"] != "ended":
            session["status"] = "waiting"
        if not replaying:
            _schedule_session_pause(session)
    elif kind == "error":
        if session["status"] != "ended":
            _freeze_session_active_time(session)
            session["status"] = "error"
            session["error"] = str(event.get("error") or "Claude Code failed")
            # An errored session can never take another message (the
            # message route 409s it), so it is over: stop its sandbox
            # and give its slot back now instead of leaking both
            # until a restart.
            if not replaying:
                _kill_session_sandbox(session)
                _release_session_slot(session)
        _cancel_session_timer(session, "_pause_timer")


def _sync_session_events(session):
    """Read any new events.jsonl lines into the record. Synchronous (call
    via to_thread from async code, or directly from the pause timer thread
    for the final pre-pause snapshot)."""
    desktop = session.get("_desktop")
    if desktop is None:
        return
    try:
        content = desktop.files.read(SESSION_EVENTS_PATH)
    except Exception:
        return  # file not there yet, or the sandbox is mid-transition
    if not isinstance(content, str):
        return
    lines = content.splitlines()
    new_lines = lines[session["_events_lines"]:]
    if not new_lines:
        session["_events_lines"] = len(lines)
        return
    session["_events_lines"] = len(lines)
    for line in new_lines:
        line = line.strip()
        if not line:
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        _ingest_runner_event(session, event)


async def _session_sync_loop(session):
    while session["status"] not in ("paused", "ended", "error"):
        await asyncio.to_thread(_sync_session_events, session)
        await asyncio.sleep(SESSION_SYNC_INTERVAL)


def _pause_session(session):
    """Timer-thread body: snapshot the events, then pause the sandbox.
    Paused sandboxes cost $0; resume restores memory (runner + Claude keep
    their state) and restarts the 1-hour continuous window."""
    if session["status"] != "waiting":
        return
    _sync_session_events(session)  # final snapshot before the files go dark
    if session["status"] != "waiting":
        return  # a turn started during the snapshot; stay awake
    desktop = session.get("_desktop")
    if desktop is None:
        return
    try:
        desktop.pause()
    except Exception:
        _schedule_session_pause(session)  # retry after another grace period
        return
    _freeze_session_active_time(session)
    session["status"] = "paused"
    session["paused_at"] = time.time()
    # A paused sandbox burns nothing and holds no concurrency slot;
    # resume re-acquires. This is what lets many seats wait on human
    # approvals at once while only a few run (2026-12-14).
    _release_session_slot(session)
    timer = threading.Timer(
        SESSION_IDLE_KILL_SECONDS, _expire_session, args=(session,)
    )
    timer.daemon = True
    session["_kill_timer"] = timer
    timer.start()


def _kill_session_sandbox(session):
    desktop = session.get("_desktop")
    if desktop is None:
        return
    try:
        desktop.kill()
        return
    except Exception:
        pass
    if session["status"] == "paused":
        # A paused sandbox may refuse a direct kill; resume, then kill.
        try:
            from e2b_desktop import Sandbox

            resumed = Sandbox.connect(
                session["sandbox_id"],
                api_key=os.environ.get("E2B_API_KEY"),
                timeout=WORK_SANDBOX_TIMEOUT,
            )
            resumed.kill()
        except Exception:
            pass


def _expire_session(session):
    """A conversation paused for SESSION_IDLE_KILL_SECONDS ends itself."""
    if session["status"] != "paused":
        return
    session["status"] = "ended"
    _kill_session_sandbox(session)
    _release_session_slot(session)


def _terminate_session(session):
    """End a session now: cancel its timers, stop its sync loop, kill
    its sandbox and release its concurrency slot. Synchronous and
    idempotent — the /end route runs it in a thread and the idle
    reaper runs it in its own thread. Returns True when this call is
    the one that ended the session."""
    if session["status"] == "ended":
        return False
    _cancel_session_timer(session, "_pause_timer")
    _cancel_session_timer(session, "_kill_timer")
    _freeze_session_active_time(session)
    session["status"] = "ended"
    sync_task = session.get("_sync_task")
    loop = session.get("_loop")
    if sync_task is not None and loop is not None:
        loop.call_soon_threadsafe(sync_task.cancel)
    _kill_session_sandbox(session)
    _release_session_slot(session)
    return True


async def _resume_session(session):
    """Resume a paused sandbox: memory restore brings the runner and the
    Claude session back exactly where they froze."""
    from e2b_desktop import Sandbox

    if session.get("_slot_released"):
        # Paused sessions hold no slot; becoming active takes one.
        await asyncio.wait_for(_session_semaphore.acquire(), timeout=30)
        session["_slot_released"] = False
    _cancel_session_timer(session, "_kill_timer")
    try:
        desktop = await asyncio.to_thread(
            Sandbox.connect,
            session["sandbox_id"],
            api_key=os.environ["E2B_API_KEY"],
            timeout=WORK_SANDBOX_TIMEOUT,
        )
    except Exception:
        _release_session_slot(session)
        raise
    session["_desktop"] = desktop
    session["_active_started_at"] = time.time()
    await asyncio.to_thread(_refresh_sandbox_browser_gate, session)
    try:
        session["stream_url"] = await asyncio.to_thread(_start_stream, desktop)
    except Exception:
        pass  # the pre-pause stream may still be live; keep its URL
    session["status"] = "waiting"
    session["paused_at"] = None
    if not session["events"]:
        # Recovered placeholder: replay history into the record and
        # restore the inbox sequence so new deliveries never reuse a
        # filename the runner already marked seen.
        session["_replaying"] = True
        try:
            await asyncio.to_thread(_sync_session_events, session)
            await asyncio.to_thread(_restore_inbox_seq, session)
        finally:
            session["_replaying"] = False
        if session["status"] not in ("error", "ended"):
            session["status"] = "waiting"
            _schedule_session_pause(session)
    else:
        await asyncio.to_thread(_sync_session_events, session)
    session["_sync_task"] = asyncio.create_task(_session_sync_loop(session))


def _refresh_sandbox_browser_gate(session):
    """HIGH-1: rewrite the computer CLI + browser policy into a
    resumed/recovered sandbox, so a session created before this
    fix does not keep the old ungated CLI. The policy is restored
    from the registry descriptor when the record does not carry
    one; a pre-fix sandbox has neither, which correctly lands on
    the safe default (act denied). Best effort with a log line —
    a failed refresh must not block resume, but it is never
    silent."""
    desktop = session.get("_desktop")
    if desktop is None:
        return
    try:
        try:
            raw = desktop.files.read(SESSION_REGISTRY_PATH)
            descriptor = json.loads(raw) if isinstance(raw, str) else {}
            if isinstance(descriptor, dict) and "browser_policy" in descriptor:
                session["_browser_policy"] = _normalize_browser_policy(
                    descriptor.get("browser_policy"))
        except Exception:
            pass
        desktop.files.write(COMPUTER_CLI_PATH, COMPUTER_CLI_PY)
        _write_browser_policy(desktop, session.get("_browser_policy"))
    except Exception as exc:
        print(f"[sessions] browser gate refresh failed "
              f"{session.get('id')}: {exc}", flush=True)


def _restore_inbox_seq(session):
    desktop = session.get("_desktop")
    if desktop is None:
        return
    try:
        entries = desktop.files.list(SESSION_INBOX_DIR)
    except Exception:
        return
    highest = session.get("_inbox_seq", 0)
    for entry in entries or []:
        name = getattr(entry, "name", None) or (
            entry.get("name") if isinstance(entry, dict) else ""
        )
        stem = str(name).split(".")[0]
        if stem.isdigit():
            highest = max(highest, int(stem))
    session["_inbox_seq"] = highest


# --- Durability: session recovery after server restart (2026-12-14) ---
# E2B is the registry: session sandboxes carry metadata tags, paused
# ones cost $0 for up to 7 days, and the descriptor + event log live
# inside the sandbox. On boot the server lists tagged sandboxes and
# reattaches: running ones reconnect + replay; paused ones register
# as placeholders that resume (with replay) on the next message or
# answer. A deploy or crash no longer orphans live business state.

_recovered_sessions = {"count": 0, "at": None, "error": None}


def _recovered_session_record(session_id, sandbox_id, metadata, status):
    now = time.time()
    try:
        created_at = float(metadata.get("archetype_created_at") or now)
    except (TypeError, ValueError):
        created_at = now
    runtime = None
    if metadata.get("archetype_org_id") or metadata.get("archetype_agent_id"):
        runtime = {
            "app_url": None,
            "run_token": None,
            "organization_id": metadata.get("archetype_org_id") or None,
            "agent_id": metadata.get("archetype_agent_id") or None,
        }
    return {
        "id": session_id,
        "provider": metadata.get("archetype_provider") or "anthropic",
        "model": None,
        "provider_notice": None,
        "effective_model": metadata.get("archetype_model") or None,
        "status": status,
        "sandbox_id": sandbox_id,
        "stream_url": None,
        "events": [],
        "pending_question": None,
        "totals": {"turns": 0, "cost_usd": 0.0, "cost_reported": False, "cost_basis": None},
        "error": None,
        "created_at": created_at,
        "last_activity_at": now,
        "paused_at": now if status == "paused" else None,
        "_runtime": runtime,
        "_active_seconds": 0.0,
        "_active_started_at": now,
        "_desktop": None,
        "_lock": threading.Lock(),
        "_events_lines": 0,
        "_inbox_seq": 0,
        "_pause_timer": None,
        "_kill_timer": None,
        "_sync_task": None,
        "_setup_task": None,
        "_loop": None,
        "_slot_released": True,
        "_screenshots": {},
        "_shot_pending": {},
        "_web_pending": {},  # Leg 2: tool_use_id -> {action, verb, host, armed_at}
        "_browser_seconds": 0.0,  # Leg 2: headless subset of active_seconds
        "_browser_actions": 0,
        "_takeover_open": False,
        "_artifacts": {},
        "_turn_writes": [],
        "_turn_refs": [],
        "_work_sweep_since": now,
        "_work_sweep_seen": {},
        "_artifact_counter": 0,
        "_browser_policy": {"act_hosts": [], "sign_in_hosts": []},
        "_recovered": True,
        "_replaying": False,
    }


def _list_tagged_session_sandboxes():
    from e2b_desktop import Sandbox

    # No server-side query: SDK query shapes vary by version (a dict
    # query crashed recovery on first deploy, 2026-12-14). List all
    # running+paused and filter by tag client-side.
    paginator = Sandbox.list(api_key=os.environ["E2B_API_KEY"])
    found = []
    while True:
        items = paginator.next_items()
        for item in items or []:
            metadata = getattr(item, "metadata", None) or (
                item.get("metadata") if isinstance(item, dict) else None
            ) or {}
            if metadata.get("archetype_kind") == "session":
                found.append(item)
        if not getattr(paginator, "has_next", False):
            break
    return found


async def _recover_sessions():
    if not os.environ.get("E2B_API_KEY"):
        return
    try:
        sandboxes = await asyncio.to_thread(_list_tagged_session_sandboxes)
    except Exception as exc:
        _recovered_sessions["error"] = str(exc)[:300]
        print(f"[sessions] recovery list failed: {exc}", flush=True)
        return
    recovered = 0
    for info in sandboxes:
        if isinstance(info, dict):
            metadata = info.get("metadata") or {}
            sandbox_id = info.get("sandbox_id") or info.get("sandboxId") or info.get("sandboxID")
            state = str(info.get("state") or "").lower()
        else:
            metadata = getattr(info, "metadata", None) or {}
            sandbox_id = getattr(info, "sandbox_id", None) or getattr(info, "sandboxId", None)
            state = str(getattr(info, "state", "") or "").lower()
        session_id = metadata.get("archetype_session_id")
        if not session_id or not sandbox_id:
            continue
        with _sessions_lock:
            known = session_id in agent_sessions
        if known:
            continue
        if "paused" in state:
            session = _recovered_session_record(session_id, sandbox_id, metadata, "paused")
            session["_loop"] = asyncio.get_running_loop()
            timer = threading.Timer(
                SESSION_IDLE_KILL_SECONDS, _expire_session, args=(session,)
            )
            timer.daemon = True
            session["_kill_timer"] = timer
            timer.start()
            _register_session(session)
            recovered += 1
            continue
        # Running: reconnect and replay so status/totals/pending
        # question reflect reality, then keep syncing.
        session = _recovered_session_record(session_id, sandbox_id, metadata, "waiting")
        session["_loop"] = asyncio.get_running_loop()
        try:
            from e2b_desktop import Sandbox

            desktop = await asyncio.to_thread(
                Sandbox.connect,
                sandbox_id,
                api_key=os.environ["E2B_API_KEY"],
                timeout=WORK_SANDBOX_TIMEOUT,
            )
            session["_desktop"] = desktop
            try:
                raw = await asyncio.to_thread(desktop.files.read, SESSION_REGISTRY_PATH)
                descriptor = json.loads(raw) if isinstance(raw, str) else {}
                if isinstance(descriptor, dict):
                    session["provider"] = descriptor.get("provider") or session["provider"]
                    session["model"] = descriptor.get("model")
                    session["effective_model"] = (
                        descriptor.get("effective_model") or session["effective_model"]
                    )
                    session["provider_notice"] = descriptor.get("provider_notice")
                    try:
                        session["_browser_policy"] = (
                            _normalize_browser_policy(
                                descriptor.get("browser_policy")))
                    except ValueError:
                        pass  # keep safe default; sandbox file governs CLI
            except Exception:
                pass
            await asyncio.to_thread(_refresh_sandbox_browser_gate, session)
            session["_replaying"] = True
            try:
                await asyncio.to_thread(_sync_session_events, session)
                await asyncio.to_thread(_restore_inbox_seq, session)
            finally:
                session["_replaying"] = False
            try:
                session["stream_url"] = await asyncio.to_thread(_start_stream, desktop)
            except Exception:
                pass
            # It is already running; take a slot if one is free.
            try:
                await asyncio.wait_for(_session_semaphore.acquire(), timeout=0.1)
                session["_slot_released"] = False
            except asyncio.TimeoutError:
                pass
            _register_session(session)
            if session["status"] not in ("error", "ended"):
                session["_sync_task"] = asyncio.create_task(_session_sync_loop(session))
                if session["status"] == "waiting":
                    _schedule_session_pause(session)
            recovered += 1
        except Exception as exc:
            print(f"[sessions] recovery reattach failed {session_id}: {exc}", flush=True)
    _recovered_sessions.update(
        {"count": recovered, "at": time.time(), "error": None}
    )
    if recovered:
        print(f"[sessions] recovered {recovered} session(s) after restart", flush=True)


async def _deliver_session_inbox(session, entry):
    session["_inbox_seq"] += 1
    name = f"{session['_inbox_seq']:06d}.json"
    await asyncio.to_thread(
        session["_desktop"].files.write,
        f"{SESSION_INBOX_DIR}/{name}",
        json.dumps(entry),
    )


# --- Session attachments (Build 3) -------------------------------------------
#
# A message's attachments arrive as descriptors (name + the app
# file store's https URL). The server fetches the bytes itself —
# https only, capped, timed out — and writes them into the
# sandbox's session attachments folder, where the runner picks
# them up: images become image content blocks the model can see;
# every other file is named to the agent by its path. A failed
# fetch or write never fails the message: the text is delivered
# regardless and the user_message event reports which attachments
# did not make it, so the thread never pretends a file arrived
# that did not.

SESSION_ATTACHMENTS_DIR = SESSION_DIR + "/attachments"
ATTACHMENT_MAX_COUNT = 6
ATTACHMENT_MAX_BYTES = 8 * 1024 * 1024
ATTACHMENT_FETCH_TIMEOUT = 30.0


def _safe_attachment_filename(name, seq):
    """A sandbox-safe file name for one attachment: basename only,
    no separators or control characters, bounded, made unique by
    the message's inbox sequence number."""
    base = str(name or "attachment").replace("\\", "/").split("/")[-1]
    base = "".join(ch if (ch.isalnum() or ch in "._- ") else "_" for ch in base).strip()
    if not base or base in (".", ".."):
        base = "attachment"
    return f"{seq:06d}-{base[:120]}"


def _attachment_descriptors(attachments):
    """The event-facing descriptors for a message's attachments:
    name, media type, kind and URL, bounded — no bytes, ever."""
    out = []
    for att in (attachments or [])[:ATTACHMENT_MAX_COUNT]:
        name = str(getattr(att, "name", "") or "").strip()
        url = str(getattr(att, "url", "") or "").strip()
        if not name or not url:
            continue
        # The request vocabulary is mime_type; the event/inbox
        # vocabulary is media_type. The translation happens here.
        media = str(getattr(att, "mime_type", "") or "").strip()
        kind = getattr(att, "kind", None) or ("image" if media.startswith("image/") else "file")
        out.append({"name": name[:200], "media_type": media[:120], "kind": kind, "url": url[:2000]})
    return out


def _mention_descriptors(mentions):
    """The event-facing @mention descriptors: type/id/label only,
    bounded — the expansion context already rode in the text."""
    out = []
    for raw in (mentions or [])[:12]:
        if not isinstance(raw, dict):
            continue
        mtype = str(raw.get("type") or "").strip()
        mid = str(raw.get("id") or "").strip()
        label = str(raw.get("label") or "").strip()
        if mtype not in ("agent", "tool", "task", "objective") or not mid or not label:
            continue
        out.append({"type": mtype, "id": mid[:120], "label": label[:120]})
    return out


async def _fetch_attachment_bytes(url):
    """Downloads one attachment's bytes: https only (including
    after redirects), size-capped, timed out. Raises on any
    failure; the caller records the attachment as undelivered."""
    if not url.lower().startswith("https://"):
        raise ValueError("attachment URL is not https")
    async with httpx.AsyncClient(timeout=ATTACHMENT_FETCH_TIMEOUT, follow_redirects=True) as client:
        async with client.stream("GET", url) as response:
            response.raise_for_status()
            if not str(response.url).lower().startswith("https://"):
                raise ValueError("attachment URL redirected away from https")
            chunks = []
            total = 0
            async for chunk in response.aiter_bytes():
                total += len(chunk)
                if total > ATTACHMENT_MAX_BYTES:
                    raise ValueError("attachment is too large")
                chunks.append(chunk)
    return b"".join(chunks)


async def _place_session_attachments(session, attachments):
    """Fetches and sandbox-writes every attachment, in order.
    Returns a list parallel to the input descriptors: an inbox
    reference ({name, media_type, path}) per placed file, None per
    failure. Failures are per-file, never fatal to the message."""
    desktop = session.get("_desktop")
    placed = []
    seq = session.get("_inbox_seq", 0) + 1
    for att in attachments or []:
        try:
            if desktop is None:
                raise ValueError("session has no computer yet")
            data = await _fetch_attachment_bytes(str(getattr(att, "url", "") or ""))
            filename = _safe_attachment_filename(getattr(att, "name", ""), seq)
            path = f"{SESSION_ATTACHMENTS_DIR}/{filename}"
            await asyncio.to_thread(desktop.files.write, path, data)
            placed.append(
                {
                    "name": str(getattr(att, "name", "") or filename),
                    "media_type": str(getattr(att, "mime_type", "") or ""),
                    "path": path,
                }
            )
        except Exception:
            placed.append(None)
    return placed


def _register_session(session):
    with _sessions_lock:
        agent_sessions[session["id"]] = session
        while len(agent_sessions) > MAX_SESSIONS:
            finished = [
                s
                for s in agent_sessions.values()
                if s["status"] in ("ended", "error")
            ]
            if not finished:
                break
            oldest = min(finished, key=lambda s: s["created_at"])
            del agent_sessions[oldest["id"]]


def _get_session_or_404(session_id):
    with _sessions_lock:
        session = agent_sessions.get(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="unknown session_id")
    return session


async def _setup_session(session):
    """Background setup: install Claude Code if needed, write the runner,
    launch it, and start the event sync loop."""
    desktop = session["_desktop"]
    shim = {"log": "", "_desktop": None, "_flush_disabled": True, "_last_flush": 0.0}
    try:
        if session["status"] == "ended":
            return
        if not _claude_available(desktop):
            _install_claude(desktop, shim)
        await asyncio.to_thread(
            desktop.files.write, SESSION_RUNNER_PATH, SESSION_RUNNER_PY
        )
        # The computer CLI: every session's GUI hands (screenshot /
        # mouse / keyboard), taught by the harness prompt.
        await asyncio.to_thread(
            desktop.files.write, COMPUTER_CLI_PATH, COMPUTER_CLI_PY
        )
        # HIGH-1: browser policy into the sandbox before the agent
        # starts; the CLI enforces it on every web-act click/type.
        await asyncio.to_thread(
            _write_browser_policy, desktop, session.get("_browser_policy")
        )
        if session.get("_runtime"):
            # A runtime session's agent operates Archetype through the
            # bridge CLI; write it into the working directory before
            # the runner starts.
            await asyncio.to_thread(
                desktop.files.write, RUNTIME_BRIDGE_CLI_PATH, RUNTIME_BRIDGE_CLI_PY
            )
        await asyncio.to_thread(desktop.files.write, SESSION_EVENTS_PATH, "")
        runtime = session.get("_runtime") or {}
        await asyncio.to_thread(
            desktop.files.write,
            SESSION_REGISTRY_PATH,
            json.dumps(
                {
                    "session_id": session["id"],
                    "provider": session["provider"],
                    "model": session["model"],
                    "effective_model": session["effective_model"],
                    "provider_notice": session.get("provider_notice"),
                    "browser_policy": session.get("_browser_policy"),
                    "created_at": session["created_at"],
                    "runtime": {
                        "app_url": runtime.get("app_url"),
                        "organization_id": runtime.get("organization_id"),
                        "agent_id": runtime.get("agent_id"),
                    }
                    if runtime
                    else None,
                }
            ),
        )
        # A terminal on the desktop tails the readable session log, so the
        # Watch panel shows the work as it happens. Best effort.
        try:
            desktop.commands.run(f"touch {SESSION_LOG_PATH}", timeout=30)
            desktop.commands.run(
                "nohup xfce4-terminal --title 'Agent session — live' "
                f"-e 'tail -f {SESSION_LOG_PATH}' >/dev/null 2>&1 &",
                background=True,
                timeout=30,
            )
        except Exception:
            pass
        if session["status"] == "ended":
            _kill_session_sandbox(session)
            return
        cmd = _PATH_PREFIX + f"python3 {SESSION_RUNNER_PATH}"
        if session["provider"] == "anthropic" and session["model"]:
            cmd += " --model " + shlex.quote(session["model"])
        envs = _claude_env(session["provider"], session["model"])
        # The harness operating contract rides the runner's env; the
        # runner appends it to Claude Code's system prompt. Not a
        # secret — doctrine, identical for every session.
        envs = {**envs, "ARCHETYPE_HARNESS_PROMPT": ARCHETYPE_HARNESS_PROMPT}
        runtime = session.get("_runtime")
        if runtime:
            # The run's capability token and the app URL ride in the
            # session environment only — never in the brief text,
            # never in an event, never logged. The runner's Claude
            # process inherits them, and the bridge CLI reads them
            # from here. The token is a scoped capability (one run,
            # one organization, expiring); it is not a provider key
            # and grants nothing outside the run's bridge operations.
            envs = {
                **envs,
                "ARCHETYPE_RUN_TOKEN": runtime["run_token"],
                "ARCHETYPE_APP_URL": runtime["app_url"],
            }
        desktop.commands.run(
            cmd,
            background=True,
            envs=envs,
            cwd=WORK_DIR,
            timeout=WORK_SANDBOX_TIMEOUT,
        )
        session["_sync_task"] = asyncio.create_task(_session_sync_loop(session))
    except Exception as exc:
        if session["status"] != "ended":
            _freeze_session_active_time(session)
            session["status"] = "error"
            session["error"] = f"session setup failed: {exc}"
        _kill_session_sandbox(session)
        _release_session_slot(session)


def _check_session_prereqs(provider):
    """The provider/E2B readiness checks every session start shares."""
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


def _session_start_response(session):
    return {
        "session_id": session["id"],
        "sandbox_id": session["sandbox_id"],
        "stream_url": session["stream_url"],
        "status": "starting",
        "provider": session["provider"],
        "model": session["model"],
        "provider_notice": session.get("provider_notice"),
        "effective_model": session["effective_model"],
        "browser_policy": session.get("_browser_policy"),
    }


async def _create_v3_session(provider, model, runtime=None,
                             browser_policy=None):
    """Creates and registers a v3 session and kicks off its setup.

    `runtime` (Agentic Runtime V1) binds the session to one Archetype
    runtime run: {"app_url", "run_token", "organization_id",
    "agent_id"}. A runtime session IS a v3 session — same pause rule,
    events, totals and lifecycle — with three extras handled in
    _setup_session: the bridge CLI written into the sandbox, and the
    run token + app URL in the session environment for that CLI. The
    token stays server-side memory + sandbox env; it never enters a
    response (responses are hand-shaped) or an event.
    """
    provider, model, provider_notice = await asyncio.to_thread(
        _resolve_provider, provider, model
    )
    try:
        await asyncio.wait_for(_session_semaphore.acquire(), timeout=0.1)
    except asyncio.TimeoutError:
        raise HTTPException(
            status_code=429,
            detail=f"Too many live sessions (max {MAX_CONCURRENT_SESSIONS})",
        )

    session = {
        "id": str(uuid.uuid4()),
        "provider": provider,
        "model": model,
        "provider_notice": provider_notice,
        "effective_model": model
        or (DEFAULT_MODEL if provider == "openrouter" else None),
        "status": "starting",
        "sandbox_id": None,
        "stream_url": None,
        "events": [],
        "pending_question": None,
        "totals": {"turns": 0, "cost_usd": 0.0, "cost_reported": False, "cost_basis": None},
        "error": None,
        "created_at": time.time(),
        "last_activity_at": time.time(),
        "paused_at": None,
        "_runtime": runtime,
        "_active_seconds": 0.0,
        "_active_started_at": time.time(),
        "_desktop": None,
        "_lock": threading.Lock(),
        "_events_lines": 0,
        "_inbox_seq": 0,
        "_pause_timer": None,
        "_kill_timer": None,
        "_sync_task": None,
        "_setup_task": None,
        "_loop": asyncio.get_running_loop(),
        "_slot_released": False,
        "_screenshots": {},  # Build 4: event seq -> captured step image bytes
        "_shot_pending": {},  # Build 4: tool_use_id -> capture armed for its result
        "_web_pending": {},  # Leg 2: tool_use_id -> {action, verb, host, armed_at}
        "_browser_seconds": 0.0,  # Leg 2: headless subset of active_seconds, never priced twice
        "_browser_actions": 0,
        "_takeover_open": False,  # Leg 2: human desktop takeover interval open
        "_artifacts": {},  # Build A: artifact key -> harvested file awaiting pickup (bytes, or a path reference for a large file)
        "_turn_writes": [],  # Build A: file-producing tool paths seen in the current turn
        "_turn_refs": [],  # Build A: workdir paths the current turn's prose / tool inputs point at
        "_work_sweep_since": time.time(),  # Build A: workdir sweep watermark (see the block comment)
        "_work_sweep_seen": {},  # Build A: swept path -> mtime last announced
        "_artifact_counter": 0,  # Build A: next artifact cache key
        # HIGH-1: normalized at the endpoint; None here = safe default.
        "_browser_policy": _normalize_browser_policy(browser_policy),
    }
    try:
        desktop = await asyncio.to_thread(
            _create_desktop,
            {
                "archetype_kind": "session",
                "archetype_session_id": session["id"],
                "archetype_provider": provider,
                "archetype_model": session["effective_model"] or "",
                "archetype_org_id": (runtime or {}).get("organization_id") or "",
                "archetype_agent_id": (runtime or {}).get("agent_id") or "",
                "archetype_created_at": str(int(session["created_at"])),
            },
        )
        session["_desktop"] = desktop
        session["sandbox_id"] = desktop.sandbox_id
        session["stream_url"] = await asyncio.to_thread(_start_stream, desktop)
        # The inbox exists from the start, so a first message sent while
        # Claude Code is still installing is queued, not rejected.
        await asyncio.to_thread(
            desktop.commands.run,
            f"mkdir -p {SESSION_INBOX_DIR}",
            timeout=60,
        )
    except Exception as exc:
        if session["_desktop"] is not None:
            try:
                session["_desktop"].kill()
            except Exception:
                pass
        _session_semaphore.release()
        raise HTTPException(status_code=502, detail=f"failed to start desktop sandbox: {exc}")

    if provider_notice:
        # persistent: the app must not fold this fact into the
        # liveness line, where the next status would overwrite it.
        _session_append_event(
            session, {"kind": "status", "text": provider_notice, "persistent": True}
        )
    _register_session(session)
    session["_setup_task"] = asyncio.create_task(_setup_session(session))
    return session


@app.post("/api/session")
async def create_session(
    payload: SessionCreateRequest, x_app_secret: str | None = Header(default=None)
):
    check_app_secret(x_app_secret)
    browser_policy = _browser_policy_or_400(payload.browser_policy)
    provider = (payload.provider or "anthropic").lower()
    _check_session_prereqs(provider)
    session = await _create_v3_session(
        provider, payload.model, browser_policy=browser_policy)
    return _session_start_response(session)


class RuntimeSessionRequest(BaseModel):
    app_url: str
    run_token: str
    objective: str
    organization_id: str
    provider: str | None = None
    model: str | None = None
    agent_id: str | None = None
    context: str | None = None
    objectives: str | None = None
    resume_state: str | None = None
    # HIGH-1: {act_hosts, sign_in_hosts}; omitted = act denied.
    browser_policy: BrowserPolicyIn | None = None


def _compose_runtime_brief(payload):
    """The runtime session's first message: the standing context (when
    the app composed one — agent instructions + recalled memories, in
    exactly the format a conversation's first message carries, so the
    thread strips it the same way) followed by the visible brief.

    The brief states the objective and the operating contract: plan
    into steps, work through the bridge CLI for Archetype operations
    and the computer for everything else, keep steps current, and
    close the run. The run token is NOT part of this text — it lives
    only in the session environment, because message text lands in
    events and logs.
    """
    lines = [
        "You are working a recorded runtime run for your organization in Archetype.",
        "",
        "OBJECTIVE",
        payload.objective.strip(),
    ]
    objectives = (payload.objectives or "").strip()
    if objectives:
        lines += ["", "THE ORGANIZATION'S OBJECTIVES", objectives]
    resume_state = (payload.resume_state or "").strip()
    if resume_state:
        # A resumed run (Phase 6): the app composed the recorded
        # step state from the run's records. The agent continues
        # THIS run — completed steps are done, not a template for
        # a fresh plan.
        lines += [
            "",
            "RESUMING THIS RUN",
            "This run was already started and has recorded work — you are continuing it, not starting over.",
            "The state below comes from the run's own step records. Steps listed as complete are done:",
            "do not redo them. Continue from the steps still open, keep the record current as you work,",
            "and close the run through the bridge when the objective is met.",
            "",
            resume_state,
        ]
    lines += [
        "",
        "HOW TO WORK THIS RUN",
        "1. Plan first: record the steps of your plan with the bridge CLI before you start executing.",
        "   Pass the JSON on stdin with a heredoc, exactly in this shape:",
        "   python3 archetype-bridge.py writeStep --stdin <<'EOF'",
        "   {\"title\": \"<step>\"}",
        "   EOF",
        "   Add every step up front; you can add more later as the work becomes clear.",
        "2. Do every Archetype operation through the bridge CLI (it is in your working directory).",
        "   ALWAYS pass the input as JSON on stdin with a heredoc, as in step 1 — never wrap the",
        "   JSON in quotes on the command line; quoting and escaping are where these calls break.",
        "   Writing the JSON to a file and calling `python3 archetype-bridge.py <operation> @input.json`",
        "   works the same way. If a call answers with a usage or example_input field, follow it",
        "   exactly — it is showing you the working shape for that operation. Example:",
        "   python3 archetype-bridge.py createTask --stdin <<'EOF'",
        "   {\"title\": \"<task title>\", \"owner\": \"<who is responsible>\", \"owner_type\": \"ai\"}",
        "   EOF",
        "   Operations: createAgent, updateAgent, createTask, updateTask, listEntities, getEntity, writeStep, completeRun, failRun.",
        "   listEntities / getEntity accept entity names: Organization, Agent, Task, Workflow, RuntimeRun, RuntimeStep.",
        "   createTask takes the assignment at create: owner (the person or agent responsible) and owner_type —",
        "   exactly \"human\" or \"ai\"; updateTask accepts the same fields. Any other owner_type is refused,",
        "   with the valid values named in the refusal.",
        "   Everything the bridge does is scoped to this run's organization; other organizations' records are refused.",
        "   Use your computer and your other tools for everything that is not an Archetype operation.",
        "3. Keep the record honest as you work: mark each step in_progress when you start it and complete or",
        "   failed when it ends (writeStep with the step id and the new status).",
        "   A step that fails may be reopened (writeStep back to in_progress) at most 3 times; past that the",
        "   bridge refuses and the step stays failed. Do not loop on a failing step: record what failed in",
        "   the step's detail, take a different approach as a new step, or escalate with failRun and the",
        "   explanation instead.",
        "4. Finish through the bridge, not just in chat:",
        "   - Success:",
        "     python3 archetype-bridge.py completeRun --stdin <<'EOF'",
        "     {\"result_summary\": \"<what was done and how it was checked>\"}",
        "     EOF",
        "   - Blocked or impossible:",
        "     python3 archetype-bridge.py failRun --stdin <<'EOF'",
        "     {\"reason\": \"<why>\"}",
        "     EOF",
        "   Before you call completeRun, mark each finished step complete by writing it again with",
        "   writeStep, its step id, and status \"complete\".",
        "   Never claim work is done in Archetype unless the bridge confirms it, and never say the run is",
        "   verified — verification is the platform's job, not yours.",
        "   This run may carry a spending budget, which the platform enforces when you call completeRun:",
        "   if the priced spend has passed the budget, completion is refused with the numbers and the run",
        "   moves to awaiting_approval — its owner decides (approve the overage, extend the budget, or close",
        "   the run). If that happens, stop working the run and say so plainly in chat; nothing you do can",
        "   complete it, and further work only adds spend its owner has not accepted.",
        "   The user may have declared verification checks for this run when they created it; you cannot set",
        "   or change them. When you call completeRun, the platform reads the records back and runs those",
        "   checks, and the response tells you the outcome: verified, or reopened with the failed checks",
        "   named. If the run reopens, fix the gap the failed checks name and call completeRun again.",
        "5. If you need a decision, ask the user with your question tool and keep working on anything that",
        "   does not depend on the answer.",
    ]
    brief = "\n".join(lines)
    # The standing context is concatenated with no separator, exactly
    # as the app's own first-message composition joins its layers, so
    # the conversation thread strips it back off the same way.
    context = (payload.context or "").strip()
    return f"{context}{brief}" if context else brief


@app.post("/api/runtime-session")
async def create_runtime_session(
    payload: RuntimeSessionRequest, x_app_secret: str | None = Header(default=None)
):
    """Starts a v3 session bound to one Archetype runtime run and
    delivers the runtime brief as its first message.

    The run token arrives in the body from the app (which received it
    once, from run creation) and is placed ONLY in the sandbox
    session's environment. It is a scoped capability — one run, one
    organization, expiring, revocable — not a provider key and not a
    sandbox credential.
    """
    check_app_secret(x_app_secret)
    provider = (payload.provider or "anthropic").lower()
    _check_session_prereqs(provider)
    app_url = (payload.app_url or "").strip().rstrip("/")
    if not app_url.startswith(("https://", "http://")):
        raise HTTPException(status_code=400, detail="app_url must be an http(s) URL")
    run_token = (payload.run_token or "").strip()
    if not run_token:
        raise HTTPException(status_code=400, detail="run_token is required")
    objective = (payload.objective or "").strip()
    if not objective:
        raise HTTPException(status_code=400, detail="objective is required")
    organization_id = (payload.organization_id or "").strip()
    if not organization_id:
        raise HTTPException(status_code=400, detail="organization_id is required")

    runtime = {
        "app_url": app_url,
        "run_token": run_token,
        "organization_id": organization_id,
        "agent_id": (payload.agent_id or "").strip() or None,
    }
    browser_policy = _browser_policy_or_400(payload.browser_policy)
    session = await _create_v3_session(
        provider, payload.model, runtime=runtime,
        browser_policy=browser_policy)
    brief = _compose_runtime_brief(payload)
    _session_append_event(session, {"kind": "user_message", "text": brief})
    await _deliver_session_inbox(session, {"type": "user_message", "text": brief})
    return _session_start_response(session)


@app.post("/api/session/{session_id}/message")
async def session_message(
    session_id: str,
    payload: SessionMessageRequest,
    x_app_secret: str | None = Header(default=None),
):
    check_app_secret(x_app_secret)
    session = _get_session_or_404(session_id)
    text = payload.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="message is empty")
    if session["status"] in ("ended", "error"):
        raise HTTPException(
            status_code=409, detail=f"session is {session['status']}"
        )
    # Takeover fence (2026-12-23): while a human drives (fenced,
    # no handback note yet) a new message refuses — it must not
    # queue agent work behind the human. After handback the
    # replan note is stored; this message IS the explicit resume:
    # clear the fence and prepend the note so the agent rechecks
    # the screen the human may have changed.
    if session.get("_takeover_fenced") and not session.get("_takeover_replan_note"):
        raise HTTPException(
            status_code=409,
            detail="agent is fenced — a human is driving this computer",
        )
    if session.get("_takeover_replan_note"):
        text = session.pop("_takeover_replan_note") + "\n\n" + text
        session["_takeover_fenced"] = False
    if session["status"] == "paused":
        try:
            await _resume_session(session)
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"failed to resume sandbox: {exc}")
    _cancel_session_timer(session, "_pause_timer")
    if session["status"] != "starting":
        session["status"] = "working"
    session["last_activity_at"] = time.time()
    # Attachments (Build 3): place what can be placed BEFORE the
    # inbox delivery, so the runner finds the files when it reads
    # the message. The event reports each attachment's delivery
    # honestly; the inbox entry references only the placed files.
    descriptors = []
    placed = []
    raw_attachments = [
        att
        for att in (payload.attachments or [])[:ATTACHMENT_MAX_COUNT]
        if str(getattr(att, "name", "") or "").strip() and str(getattr(att, "url", "") or "").strip()
    ]
    if raw_attachments:
        descriptors = _attachment_descriptors(raw_attachments)
        placed = await _place_session_attachments(session, raw_attachments)
    event = {"kind": "user_message", "text": text}
    if descriptors:
        event["attachments"] = [
            {**descriptor, "delivered": bool(placed[index]) if index < len(placed) else False}
            for index, descriptor in enumerate(descriptors)
        ]
    mentions = _mention_descriptors(payload.mentions)
    if mentions:
        event["mentions"] = mentions
    _session_append_event(session, event)
    inbox_entry = {"type": "user_message", "text": text}
    delivered = [entry for entry in placed if entry]
    if delivered:
        inbox_entry["attachments"] = delivered
    await _deliver_session_inbox(session, inbox_entry)
    return {"ok": True, "session_id": session["id"], "status": session["status"]}


@app.post("/api/session/{session_id}/answer")
async def session_answer(
    session_id: str,
    payload: SessionAnswerRequest,
    x_app_secret: str | None = Header(default=None),
):
    check_app_secret(x_app_secret)
    session = _get_session_or_404(session_id)
    answer = payload.answer.strip()
    if not answer:
        raise HTTPException(status_code=400, detail="answer is empty")
    if session["status"] in ("ended", "error"):
        raise HTTPException(
            status_code=409, detail=f"session is {session['status']}"
        )
    if session["status"] == "paused":
        # Resume first: a recovered placeholder only learns its
        # pending question by replaying history on resume.
        try:
            await _resume_session(session)
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"failed to resume sandbox: {exc}")
    pending = session.get("pending_question")
    if not pending or pending.get("id") != payload.question_id:
        raise HTTPException(status_code=409, detail="no such pending question")
    _cancel_session_timer(session, "_pause_timer")
    session["status"] = "working"
    session["pending_question"] = None
    session["last_activity_at"] = time.time()
    _session_append_event(
        session,
        {"kind": "answer", "question_id": payload.question_id, "answer": answer},
    )
    await _deliver_session_inbox(
        session,
        {"type": "answer", "question_id": payload.question_id, "answer": answer},
    )
    return {"ok": True, "session_id": session["id"], "status": session["status"]}


@app.post("/api/session/{session_id}/takeover")
async def session_takeover(
    session_id: str,
    payload: SessionTakeoverRequest,
    x_app_secret: str | None = Header(default=None),
):
    """Record a human desktop takeover interval (Leg 2). VNC input is
    invisible to the runner stream, so without this the Watch step
    log cannot attribute who was driving. Appends
    {kind:"takeover", actor:"human", phase:"start"|"end", at,
    started_at|ended_at} at the natural next seq; the bridge
    persists it like any event, so stored replay keeps the interval.
    Record + label only: this does not pause the agent (that
    semantics change is Desmond's call). Duplicate start/end calls
    (optimistic UI retries) are acknowledged without a second event.
    """
    check_app_secret(x_app_secret)
    session = _get_session_or_404(session_id)
    phase = (payload.phase or "").strip().lower()
    if phase in ("started", "begin"):
        phase = "start"
    elif phase in ("ended", "stop", "finish"):
        phase = "end"
    if phase not in ("start", "end"):
        raise HTTPException(status_code=400, detail="phase must be start or end")
    if phase == "start" and session["status"] in ("ended", "error"):
        raise HTTPException(
            status_code=409, detail=f"session is {session['status']}"
        )
    is_open = bool(session.get("_takeover_open"))
    if (phase == "start" and is_open) or (phase == "end" and not is_open):
        return {
            "ok": True,
            "session_id": session["id"],
            "phase": phase,
            "duplicate": True,
            "status": session["status"],
        }
    now = time.time()
    event = {"kind": "takeover", "actor": "human", "phase": phase, "at": now}
    event["started_at" if phase == "start" else "ended_at"] = now
    _session_append_event(session, event)
    session["_takeover_open"] = phase == "start"
    session["last_activity_at"] = now
    if phase == "start":
        # The human is driving the desktop; the idle pause must not
        # freeze the sandbox under them.
        _cancel_session_timer(session, "_pause_timer")
    elif session["status"] == "waiting":
        _schedule_session_pause(session)
    return {
        "ok": True,
        "session_id": session["id"],
        "phase": phase,
        "seq": len(session["events"]) - 1,
        "status": session["status"],
    }


# --- Visible-browser takeover hooks (real, flag-off) ------------------
# The app-side executor fence (visible-browser agent port) calls
# POST /api/session/{id}/takeover-hooks/{hook} for cancel-queued /
# drain-in-flight / flush / snapshot / recheck / replan / resume /
# execute.
# Implemented 2026-12-23 against the actual session machinery:
# - cancel-queued fences the agent server-side (new messages and
#   execute verbs refuse while fenced) and removes undelivered
#   inbox entries the runner has not consumed, returning their
#   names. The runner's seen-set makes a removed file un-runnable.
# - drain-in-flight waits (bounded) for the open turn to settle,
#   then reconciles the events that landed after the fence. A
#   turn that does not settle in time refuses by name — the app
#   fence then refuses takeover and driving is never claimed
#   while the agent might still act.
# - flush syncs runner events; snapshot is a bounded state read
#   (status, event count, screenshot hash — no bytes); recheck
#   compares a snapshot against now; replan stores the handback
#   note and prepends it to the NEXT user message — it never
#   delivers a turn itself, so handback can never auto-resume
#   the agent.
# - resume is the explicit unfence (checker HOLD fix 2026-12-23):
#   Team Chat resume / approved-proposal execute sends NO user
#   message, so the app fence resume calls this hook to clear
#   _takeover_fenced. It honors the app fence epoch: only an
#   epoch NEWER than the takeover (cancel-queued) epoch unfences;
#   stale/epochless resumes refuse and the fence stays. The
#   replan note is NOT consumed — it still prepends to the next
#   user message. Replay of the same resume epoch is idempotent.
#   A user message after handback also still clears the fence
#   (the original explicit-resume path).
# - execute runs one bounded desktop verb, idempotent per
#   requestId, refusing while fenced. No navigate/URL verb.
# Flag VISIBLE_BROWSER_TAKEOVER_HOOKS != "1" keeps the named 501
# refusal, so shipping this server changes nothing until the
# flag is set on Render. App-secret gated like every session door.
TAKEOVER_HOOKS = (
    "cancel-queued", "drain-in-flight", "flush", "snapshot",
    "recheck", "replan", "resume", "execute",
)
TAKEOVER_DRAIN_TIMEOUT_SECONDS = 25.0
TAKEOVER_EXECUTE_VERBS = (
    "write", "press", "leftClick", "rightClick", "doubleClick",
    "moveMouse", "scroll",
)


def _takeover_snapshot(session):
    desktop = session.get("_desktop")
    shot_hash = None
    if desktop is not None:
        try:
            import hashlib

            raw = desktop.screenshot()
            if isinstance(raw, (bytes, bytearray)) and raw:
                shot_hash = hashlib.sha256(bytes(raw)).hexdigest()[:16]
        except Exception:
            shot_hash = None
    return {
        "status": session["status"],
        "events": len(session["events"]),
        "pending_question": bool(session.get("pending_question")),
        "screenshot_sha256_16": shot_hash,
        "fenced": bool(session.get("_takeover_fenced")),
        "at": time.time(),
    }


def _desktop_verb(desktop, verb, payload):
    """One bounded desktop verb. Method names resolve snake_case
    first (python SDK) then camelCase; a missing method is a
    named refusal, never a fake ok."""
    names = {
        "write": ("write",),
        "press": ("press",),
        "leftClick": ("left_click", "leftClick"),
        "rightClick": ("right_click", "rightClick"),
        "doubleClick": ("double_click", "doubleClick"),
        "moveMouse": ("move_mouse", "moveMouse"),
        "scroll": ("scroll",),
    }.get(verb, ())
    method = None
    for name in names:
        candidate = getattr(desktop, name, None)
        if callable(candidate):
            method = candidate
            break
    if method is None:
        return {"ok": False, "reason": f"desktop-verb-unavailable:{verb}"}
    try:
        if verb == "write":
            text = payload.get("text")
            if not isinstance(text, str) or len(text) > 2000:
                return {"ok": False, "reason": "execute-text-invalid"}
            method(text)
        elif verb == "press":
            key = payload.get("key")
            keys = key if isinstance(key, list) else [key]
            if not keys or len(keys) > 4 or any(
                not isinstance(k, str) or not k or len(k) > 32 for k in keys
            ):
                return {"ok": False, "reason": "execute-key-invalid"}
            method(keys[0] if len(keys) == 1 else keys)
        elif verb == "scroll":
            amount = payload.get("amount")
            if not isinstance(amount, (int, float)) or abs(amount) > 100:
                return {"ok": False, "reason": "execute-scroll-invalid"}
            method(amount)
        else:
            x, y = payload.get("x"), payload.get("y")
            if not all(
                isinstance(v, (int, float)) and 0 <= v <= 10000 for v in (x, y)
            ):
                return {"ok": False, "reason": "execute-coords-invalid"}
            method(int(x), int(y))
    except Exception:
        return {"ok": False, "reason": "execute-desktop-failed"}
    return {"ok": True, "verb": verb}


@app.post("/api/session/{session_id}/takeover-hooks/{hook}")
async def session_takeover_hook(
    session_id: str, hook: str, request: Request,
    x_app_secret: str | None = Header(default=None),
):
    check_app_secret(x_app_secret)
    if hook not in TAKEOVER_HOOKS:
        raise HTTPException(status_code=404, detail="unknown takeover hook")
    session = _get_session_or_404(session_id)
    if os.environ.get("VISIBLE_BROWSER_TAKEOVER_HOOKS") != "1":
        return JSONResponse(
            status_code=501,
            content={
                "ok": False,
                "reason": "visible-browser-takeover-hooks-disabled",
                "hook": hook,
            },
        )
    try:
        body = await request.json()
    except Exception:
        body = {}
    if not isinstance(body, dict):
        body = {}

    if hook == "cancel-queued":
        # Fence first, then remove undelivered inbox entries.
        # Record the app fence epoch: resume must beat it.
        session["_takeover_fenced"] = True
        epoch = body.get("epoch")
        # bool is an int subclass: epoch:true is not epoch 1.
        session["_takeover_fence_epoch"] = (
            epoch if isinstance(epoch, int) and not isinstance(epoch, bool) else 0
        )
        session["_takeover_fence_event_count"] = len(session["events"])
        cancelled = []
        desktop = session.get("_desktop")
        if desktop is not None:
            try:
                entries = await asyncio.to_thread(
                    desktop.files.list, SESSION_INBOX_DIR
                )
            except Exception:
                entries = []
            for entry in entries or []:
                name = getattr(entry, "name", None) or (
                    entry.get("name") if isinstance(entry, dict) else ""
                )
                if not str(name).endswith(".json"):
                    continue
                # Only entries the runner has not consumed can be
                # cancelled; consumed ones are the drain's job.
                # The runner marks consumption by turn_started /
                # answer events — an inbox file with no matching
                # delivery is queued. Removing is safe either way:
                # the runner's seen-set never re-runs a name.
                try:
                    await asyncio.to_thread(
                        desktop.files.remove, f"{SESSION_INBOX_DIR}/{name}"
                    )
                    cancelled.append(str(name))
                except Exception:
                    pass
        _session_append_event(
            session,
            {"kind": "takeover", "actor": "human", "phase": "fenced",
             "at": time.time(), "cancelled": cancelled},
        )
        return {"ok": True, "cancelled": cancelled}

    if hook == "drain-in-flight":
        deadline = time.monotonic() + TAKEOVER_DRAIN_TIMEOUT_SECONDS
        while session["status"] == "working":
            if time.monotonic() >= deadline:
                return JSONResponse(
                    status_code=409,
                    content={"ok": False, "reason": "drain-timeout-agent-still-working"},
                )
            await asyncio.sleep(0.25)
            await asyncio.to_thread(_sync_session_events, session)
        since = session.get("_takeover_fence_event_count", 0)
        reconciled = [
            {"kind": event.get("kind"), "seq": index}
            for index, event in enumerate(session["events"])
            if index >= since and event.get("kind") in (
                "tool_result", "turn_done", "text", "error",
            )
        ]
        return {"ok": True, "reconciled": reconciled}

    if hook == "flush":
        await asyncio.to_thread(_sync_session_events, session)
        return {"ok": True, "events": len(session["events"])}

    if hook == "snapshot":
        await asyncio.to_thread(_sync_session_events, session)
        snapshot = await asyncio.to_thread(_takeover_snapshot, session)
        session["_takeover_snapshot"] = snapshot
        return {"ok": True, "snapshot": snapshot}

    if hook == "recheck":
        if session["status"] in ("ended", "error"):
            return {"ok": False, "reason": f"session-{session['status']}"}
        current = await asyncio.to_thread(_takeover_snapshot, session)
        prior = body.get("snapshot") if isinstance(body.get("snapshot"), dict) else {}
        changed = (
            prior.get("screenshot_sha256_16") != current["screenshot_sha256_16"]
            or prior.get("events") != current["events"]
        )
        return {"ok": True, "changed": changed, "snapshot": current}

    if hook == "replan":
        # Store, never deliver: the note rides the next user
        # message (the explicit resume). Fence stays up until then.
        session["_takeover_replan_note"] = (
            "A human took over your computer and handed it back. "
            "The screen may have changed while they drove — recheck "
            "the current state (screenshot first) before acting, and "
            "do not assume your earlier plan still applies."
        )
        _session_append_event(
            session,
            {"kind": "takeover", "actor": "human", "phase": "handed-back",
             "at": time.time()},
        )
        return {"ok": True, "paused": True}

    if hook == "resume":
        # Explicit unfence from the app fence resume. Auth is the
        # app secret (checked above) + epoch honoring: the resume
        # epoch must exceed the takeover epoch recorded at
        # cancel-queued, so a stale/dropped resume from an earlier
        # takeover can never unfence a later human drive.
        epoch = body.get("epoch")
        if not session.get("_takeover_fenced"):
            return {"ok": True, "resumed": True,
                    "epoch": session.get("_takeover_resume_epoch")}
        if not isinstance(epoch, int) or isinstance(epoch, bool) or epoch <= session.get(
            "_takeover_fence_epoch", 0
        ):
            return {"ok": False, "reason": "resume-stale-epoch"}
        session["_takeover_fenced"] = False
        session["_takeover_resume_epoch"] = epoch
        _session_append_event(
            session,
            {"kind": "takeover", "actor": "human", "phase": "resumed",
             "at": time.time(), "epoch": epoch},
        )
        return {"ok": True, "resumed": True, "epoch": epoch}

    # execute
    if session.get("_takeover_fenced"):
        return {"ok": False, "reason": "agent-fenced-human-driving-or-paused"}
    verb = body.get("verb")
    if verb not in TAKEOVER_EXECUTE_VERBS:
        return {"ok": False, "reason": f"execute-verb-refused:{verb or 'missing'}"}
    request_id = body.get("requestId")
    ledger = session.setdefault("_takeover_execute_ledger", {})
    if isinstance(request_id, str) and request_id in ledger:
        return {**ledger[request_id], "replayed": True}
    desktop = session.get("_desktop")
    if desktop is None:
        return {"ok": False, "reason": "session-has-no-computer"}
    payload = body.get("payload") if isinstance(body.get("payload"), dict) else {}
    result = await asyncio.to_thread(_desktop_verb, desktop, verb, payload)
    if isinstance(request_id, str) and request_id:
        ledger[request_id] = result
        while len(ledger) > 200:
            ledger.pop(next(iter(ledger)))
    return result


@app.post("/api/session/{session_id}/end")
async def session_end(
    session_id: str, x_app_secret: str | None = Header(default=None)
):
    check_app_secret(x_app_secret)
    session = _get_session_or_404(session_id)
    if session["status"] == "ended":
        return {
            "ok": True,
            "session_id": session["id"],
            "status": "ended",
            "provider": session["provider"],
            "model": session["model"],
            "effective_model": session["effective_model"],
            "totals": session["totals"],
            "active_seconds": _session_active_seconds(session),
            **_browser_usage(session),
        }
    await asyncio.to_thread(_terminate_session, session)
    return {
        "ok": True,
        "session_id": session["id"],
        "status": "ended",
        "provider": session["provider"],
        "model": session["model"],
        "effective_model": session["effective_model"],
        "totals": session["totals"],
        "active_seconds": _session_active_seconds(session),
        "browser_policy": session.get("_browser_policy"),
        **_browser_usage(session),
    }


@app.get("/api/session/{session_id}/screenshot/{seq}")
async def session_screenshot(
    session_id: str,
    seq: int,
    x_app_secret: str | None = Header(default=None),
):
    """One step screenshot's bytes (Build 4). The app fetches the
    captures a poll's events announced, uploads them to its durable
    file store, and persists a URL reference in the event record —
    the bytes themselves never ride the event stream. A seq whose
    capture was evicted (bounded cache) or never happened is a 404:
    the step simply shows no screenshot."""
    check_app_secret(x_app_secret)
    session = _get_session_or_404(session_id)
    shot = (session.get("_screenshots") or {}).get(seq)
    if not shot:
        raise HTTPException(status_code=404, detail="no screenshot for that step")
    return Response(content=shot["data"], media_type=shot["media_type"])


@app.get("/api/session/{session_id}/artifact/{key}")
async def session_artifact(
    session_id: str,
    key: int,
    offset: int = -1,
    length: int = -1,
    x_app_secret: str | None = Header(default=None),
):
    """One harvested session file's bytes (Artifacts Build A). The
    app fetches the files a turn_done event's markers announced,
    uploads them to its durable file store, and registers an
    artifact record — the bytes themselves never ride the event
    stream. Serving POPS the entry: the upload happens immediately
    after the fetch, so the bounded cache slot frees for later
    files. An unknown or already-served key is a 404, which the
    app records as a failed artifact rather than losing the file
    silently.

    A large file's entry is a reference (path + size, no bytes —
    see the harvest section comment), and its pickup is ranged:
    ?offset=&length= serves one bounded window, read out of the
    sandbox at request time, and the entry drops when the window
    that reaches end-of-file is served. A plain GET on a reference
    streams the whole file and drops the entry as it completes.
    Ranged answers carry X-Artifact-Size / X-Artifact-Offset so a
    pickup can verify its place without trusting its own math."""
    check_app_secret(x_app_secret)
    session = _get_session_or_404(session_id)
    cache = session.get("_artifacts") or {}
    entry = cache.get(key)
    if not entry:
        raise HTTPException(status_code=404, detail="no artifact under that key")
    ranged = offset >= 0 or length >= 0
    if "data" in entry:
        data = entry["data"]
        if not ranged:
            cache.pop(key, None)
            return Response(content=data, media_type=entry["media_type"])
        start = max(0, offset)
        want = length if length > 0 else ARTIFACT_RANGE_MAX_BYTES
        piece = data[start : start + min(want, ARTIFACT_RANGE_MAX_BYTES)]
        if start + len(piece) >= len(data):
            cache.pop(key, None)
        return Response(
            content=piece,
            media_type=entry["media_type"],
            headers={
                "X-Artifact-Size": str(len(data)),
                "X-Artifact-Offset": str(start),
            },
        )
    size = entry["size"]
    if not ranged:
        cache.pop(key, None)
        return StreamingResponse(
            _iter_sandbox_file(session.get("_desktop"), entry["path"]),
            media_type=entry["media_type"],
            headers={"X-Artifact-Size": str(size)},
        )
    start = max(0, offset)
    if start >= size:
        raise HTTPException(status_code=416, detail="artifact range beyond end of file")
    want = length if length > 0 else ARTIFACT_RANGE_MAX_BYTES
    want = min(want, ARTIFACT_RANGE_MAX_BYTES, size - start)
    desktop = session.get("_desktop")
    if desktop is None:
        raise HTTPException(status_code=404, detail="the session's computer is unavailable")
    try:
        piece = _read_sandbox_range(desktop, entry["path"], start, want)
    except Exception as exc:
        raise HTTPException(
            status_code=404, detail="the harvested file could not be read"
        ) from exc
    if start + len(piece) >= size:
        cache.pop(key, None)
    return Response(
        content=piece,
        media_type=entry["media_type"],
        headers={"X-Artifact-Size": str(size), "X-Artifact-Offset": str(start)},
    )


@app.post("/api/session/{session_id}/harvest")
async def session_harvest(
    session_id: str,
    payload: SessionHarvestRequest,
    x_app_secret: str = Header(None),
):
    """Harvest one sandbox file by path, on request (Artifacts
    Build A, capture-gap fix). The turn harvest only sees the
    current turn's candidates; when the app spots a workdir path in
    a settled reply that no marker covered — the file was produced
    in an earlier turn, or a poll boundary split the turn — it asks
    here. The referenced rules apply (see _harvest_one): a
    harvestable file answers its marker (harvested, or failed with
    the reason when the file provably exists but cannot be taken);
    a path with nothing harvestable at it — outside the working
    directory, missing, unreadable — is a 404, never a failed
    artifact, because a mention is not a promise."""
    check_app_secret(x_app_secret)
    session = _get_session_or_404(session_id)
    marker = _harvest_one(session, payload.path, produced=False)
    if marker is None:
        raise HTTPException(status_code=404, detail="no harvestable file at that path")
    return marker


@app.get("/api/session/{session_id}")
async def session_status(
    session_id: str,
    since: int = 0,
    x_app_secret: str | None = Header(default=None),
):
    check_app_secret(x_app_secret)
    session = _get_session_or_404(session_id)
    with session["_lock"]:
        all_events = session["events"]
        events = all_events[since:] if 0 <= since <= len(all_events) else []
        next_cursor = len(all_events)
    running = session["status"] in ("starting", "working", "waiting")
    return {
        "session_id": session["id"],
        "status": session["status"],
        "provider": session["provider"],
        "model": session["model"],
        "effective_model": session["effective_model"],
        "sandbox_id": session["sandbox_id"],
        "stream_url": session["stream_url"] if running else None,
        "events": events,
        "next_cursor": next_cursor,
        "pending_question": session["pending_question"],
        "totals": session["totals"],
        "active_seconds": _session_active_seconds(session),
        "browser_policy": session.get("_browser_policy"),
        **_browser_usage(session),
        "error": session["error"],
    }


# --- Session idle reaper ------------------------------------------------------
# The pause path only engages once a conversation reaches "waiting",
# and its kill timer runs for hours; a session whose runner hangs
# mid-turn — or whose chat was deleted app-side without an /end —
# would otherwise hold its concurrency slot (and, until the sandbox's
# own timeout, burn computer time) until the server restarts. The
# reaper is the backstop: any live session with no user or agent
# activity for SESSION_IDLE_REAP_SECONDS is ended outright, sandbox
# stopped, slot released, one log line per reaped session.


def _reap_idle_sessions_once(now=None):
    """End every live session idle for SESSION_IDLE_REAP_SECONDS.
    Returns the number of sessions reaped."""
    now = time.time() if now is None else now
    with _sessions_lock:
        candidates = list(agent_sessions.values())
    reaped = 0
    for session in candidates:
        # Paused sessions are exempt: they cost $0, hold no slot, and
        # their lifetime is the 7-day kill timer's job. Reaping them
        # at 15 idle minutes silently capped every approval wait —
        # the exact durability failure this fixes (2026-12-14).
        if session["status"] in ("ended", "error", "paused"):
            continue
        last_activity = session.get("last_activity_at", session.get("created_at"))
        if last_activity is None:
            continue
        idle = now - last_activity
        if idle < SESSION_IDLE_REAP_SECONDS:
            continue
        was = session["status"]
        if _terminate_session(session):
            reaped += 1
            print(
                f"[sessions] reaped idle session {session['id']} "
                f"(idle {idle:.0f}s, was {was}); sandbox stopped, slot released",
                flush=True,
            )
    return reaped


def _session_reaper_loop():
    time.sleep(SESSION_REAP_INTERVAL_SECONDS)
    while True:
        try:
            _reap_idle_sessions_once()
        except Exception as exc:  # a reap failure must never kill the loop
            print(f"[sessions] idle reaper failed: {exc}", flush=True)
        time.sleep(SESSION_REAP_INTERVAL_SECONDS)


_session_reaper_thread = threading.Thread(
    target=_session_reaper_loop, daemon=True, name="session-idle-reaper"
)
_session_reaper_thread.start()


# --- Archetype scheduler loop -------------------------------------------------
# Every five minutes, POST to the Archetype app's scheduler tick so
# due Auto jobs fire with nobody watching. The app does all the work
# (it settles finished runs, then fires due jobs through this
# server); this loop only knocks. It authenticates with the same
# APP_SECRET the app uses to call this server, sent as the
# x-app-secret header, and logs only the counts the tick returns —
# never the secret, never a job's content.
#
# Failure-silent by design: a refused or failed tick is logged in one
# line and retried next cycle; it must never disturb request
# handling. One honest limit: the hosting free tier sleeps this
# process when idle, and a sleeping process cannot tick — the loop
# only runs while the service is awake (any app call wakes it, and
# ticking resumes from there).
ARCHETYPE_APP_URL = os.environ.get(
    "ARCHETYPE_APP_URL", "https://archetype-d81b6183.base44.app"
).rstrip("/")
SCHEDULER_TICK_SECONDS = 300
SCHEDULER_INITIAL_DELAY_SECONDS = 60


def _scheduler_tick_once():
    secret = os.environ.get("APP_SECRET")
    if not secret:
        return
    try:
        with httpx.Client(timeout=180) as client:
            response = client.post(
                f"{ARCHETYPE_APP_URL}/api/scheduler/tick",
                headers={"x-app-secret": secret},
            )
        if response.status_code == 200:
            data = response.json()
            errors = data.get("errors") or []
            print(
                "[scheduler] tick ok: "
                f"fired={data.get('fired', 0)} settled={data.get('settled', 0)} "
                f"skipped={data.get('skipped', 0)} errors={len(errors)}",
                flush=True,
            )
        else:
            print(f"[scheduler] tick refused: HTTP {response.status_code}", flush=True)
    except Exception as exc:  # a tick failure must never surface
        print(f"[scheduler] tick failed: {exc}", flush=True)


def _scheduler_loop():
    time.sleep(SCHEDULER_INITIAL_DELAY_SECONDS)
    while True:
        _scheduler_tick_once()
        time.sleep(SCHEDULER_TICK_SECONDS)


_scheduler_thread = threading.Thread(
    target=_scheduler_loop, daemon=True, name="archetype-scheduler"
)
_scheduler_thread.start()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "7860")))
