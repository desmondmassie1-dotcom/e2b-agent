# E2B Agent

An AI agent that lives inside Desmond's Base44 app (Archetype): **E2B cloud
sandboxes are the hands** (Python + shell in an isolated sandbox), **OpenRouter
is the brain** (one key, many models — default `meta/muse-wonder`).

Full build/deploy guide: `e2b-agent-web-base44-full-guide.md` (delivered
separately; see `~/workspace/user/files/` on this machine).

## Layout

```
agent.py                        CLI agent (private, local) — 20-step cap
test_sandbox.py                 E2B connection test
test_model.py                   OpenRouter connection test (muse-wonder first)
web/server.py                   FastAPI server — per-session sandbox, cost knobs at top
web/static/index.html           Standalone chat test page (served at /)
web/requirements.txt
web/Dockerfile                  Deploys to HF Spaces / Render on port 7860
base44/functions/agentChat.js   Base44 backend function (requires signed-in user)
base44/components/AgentChat.jsx Base44 React chat component
.env.example                    Placeholder keys only — copy to .env locally
```

## Keys

`E2B_API_KEY` and `OPENROUTER_API_KEY` go in `.env` (CLI) or your hosting
platform's secrets (web). `APP_SECRET` is a shared string you invent; the same
value goes on the server and in Base44 as `AGENT_APP_SECRET`, alongside
`AGENT_SERVER_URL`. Keys are never hardcoded and never entered in chat. Without
keys the code fails safe: the CLI/tests exit with a clear missing-key error and
the web server answers `503 keys not configured` on `/api/chat`.

`ANTHROPIC_API_KEY` (also hosting-platform secrets only) powers work mode:
`POST /api/work` starts a Claude Code job inside a visible E2B desktop sandbox
and returns a noVNC `stream_url`; poll `GET /api/work/{job_id}` for status,
log tail, and the final result. Work jobs take an optional
`{"provider": "anthropic" | "openrouter", "model": "..."}` — OpenRouter mode
runs Claude Code against OpenRouter's Anthropic-compatible endpoint using the
`OPENROUTER_API_KEY`, so non-Claude models work too.

## Run the CLI locally

```bash
python3 -m venv .venv && .venv/bin/pip install -r web/requirements.txt
cp .env.example .env   # then fill in your keys in your editor / password manager
.venv/bin/python test_sandbox.py
.venv/bin/python test_model.py
.venv/bin/python agent.py "Use Python to tell me today's date"
.venv/bin/python agent.py --model openai/gpt-4o-mini "your task"
```

## Run the web server locally

```bash
.venv/bin/uvicorn server:app --app-dir web --port 7860
# or: cd web && ../../.venv/bin/python server.py
```

Then open http://localhost:7860/ for the test chat page and
http://localhost:7860/health for `{"ok": true, "keys_configured": ...}`.

## Cost knobs

In `web/server.py` at the top: `MAX_STEPS=15`, `MAX_TASKS_PER_SESSION=25`,
`MAX_CONCURRENT=5`, `SANDBOX_TIMEOUT=300`, `ALLOWED_MODELS`.
