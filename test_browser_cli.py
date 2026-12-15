#!/usr/bin/env python3
"""Stub tests for the sandbox browser: v3/v4 CLI launch + Leg 2 server
side (headless evidence marker, browser audit/cost, takeover route).

Proves, with fake browser binaries on PATH:
  1. google-chrome-stable (the stock E2B desktop binary name) is found
     first and launched with --no-sandbox + persistent profile.
  2. A Chrome that dies on launch falls through to the next candidate
     with the attempt recorded — never a silent ok over empty desktop.
  3. browser-status reports found browsers + versions.

No E2B, no network. Run: python test_browser_cli.py
"""
import json
import os
import stat
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "web"))
import server  # noqa: E402


def write_exe(path, body):
    with open(path, "w") as fh:
        fh.write(body)
    os.chmod(path, os.stat(path).st_mode | stat.S_IEXEC)


def run_cli(cli_path, env, *args):
    proc = subprocess.run([sys.executable, cli_path, *args],
                          capture_output=True, text=True, env=env, timeout=60)
    return proc.returncode, json.loads(proc.stdout.strip().splitlines()[-1])


def main():
    tmp = tempfile.mkdtemp(prefix="browser-cli-test-")
    bindir = os.path.join(tmp, "bin")
    home = os.path.join(tmp, "home")
    os.makedirs(bindir)
    os.makedirs(home)
    cli_path = os.path.join(tmp, "archetype-computer.py")
    with open(cli_path, "w") as fh:
        fh.write(server.COMPUTER_CLI_PY)
    argv_log = os.path.join(tmp, "argv.log")
    env = dict(os.environ, PATH=bindir + ":/usr/bin:/bin", HOME=home)

    # Case 1: google-chrome-stable alive -> preferred, container flags.
    write_exe(os.path.join(bindir, "google-chrome-stable"),
              "#!/bin/sh\n"
              'if [ "$1" = "--version" ]; then echo "Google Chrome 999.0"; exit 0; fi\n'
              f'echo "$@" >> {argv_log}\n'
              "sleep 30\n")
    write_exe(os.path.join(bindir, "firefox"),
              "#!/bin/sh\n"
              'if [ "$1" = "--version" ]; then echo "Mozilla Firefox 999"; exit 0; fi\n'
              "sleep 30\n")
    code, status = run_cli(cli_path, env, "browser-status")
    assert status["preferred"] == "google-chrome-stable", status
    assert "999" in status["versions"]["google-chrome-stable"], status
    code, opened = run_cli(cli_path, env, "open-url", "https://example.com")
    assert opened["ok"] and opened["browser"] == "google-chrome-stable", opened
    assert opened["alive"] is True, opened
    logged = open(argv_log).read()
    assert "--no-sandbox" in logged and "--user-data-dir=" in logged, logged
    assert ".archetype-browser-profile" in logged, logged
    subprocess.run(["pkill", "-f", "sleep 30"], capture_output=True)
    print("case1 ok: chrome-stable preferred, flags+profile verified")

    # Case 2: Chrome dies on launch -> labeled fallback to firefox.
    write_exe(os.path.join(bindir, "google-chrome-stable"),
              "#!/bin/sh\n"
              'if [ "$1" = "--version" ]; then echo "Google Chrome 999.0"; exit 0; fi\n'
              'echo "sandbox crash" >&2\nexit 1\n')
    code, opened = run_cli(cli_path, env, "open-url", "https://example.com")
    assert opened["ok"] and opened["browser"] == "firefox", opened
    assert opened["attempts"][0]["browser"] == "google-chrome-stable", opened
    assert opened["attempts"][0]["exit_code"] == 1, opened
    subprocess.run(["pkill", "-f", "sleep 30"], capture_output=True)
    print("case2 ok: dead chrome falls through, attempt recorded")

    # Case 3: everything dies -> honest failure, no fake ok.
    write_exe(os.path.join(bindir, "firefox"),
              "#!/bin/sh\nexit 1\n")
    code, opened = run_cli(cli_path, env, "open-url", "https://example.com")
    assert code == 1 and opened["ok"] is False, opened
    tried = [a["browser"] for a in opened["attempts"]]
    assert tried[:2] == ["google-chrome-stable", "firefox"], opened
    print("case3 ok: all-dead is an honest failure")

    # Case 4: headless web tool URL guard (sandbox-computer-v4).
    for bad in ("http://127.0.0.1/admin", "file:///etc/passwd", "--headless",
                "https://192.168.1.1/", "javascript:alert(1)",
                "http://localhost:8080/"):
        code, out = run_cli(cli_path, env, "web-open", bad)
        assert code == 2 and out["ok"] is False, (bad, out)
        # Leg 2: every web verdict carries elapsed_ms for metering/audit.
        assert isinstance(out.get("elapsed_ms"), int) and out["elapsed_ms"] >= 0, out
    print("case4 ok: web-open URL guard blocks private/file/dash schemes")
    leg2_server_tests()
    battery_tests()
    high1_tests()
    print("ALL BROWSER CLI TESTS PASS")


# --- Leg 2 server side (2026-12-15): headless evidence, audit, cost, takeover
import base64 as _b64
import threading as _threading

_PNG_1PX = _b64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
)
_SHOT = "/home/user/work/session/screenshots/web-123.png"


class _Leg2Files:
    def __init__(self, blobs):
        self.blobs = blobs
        self.reads = []

    def read(self, path, format="text"):
        self.reads.append(path)
        return self.blobs[path]  # KeyError = SDK read failure


class _Leg2Desktop:
    def __init__(self, blobs=None):
        self.files = _Leg2Files(blobs or {})
        self.shots = 0
        self.killed = False

    def screenshot(self):
        self.shots += 1
        return _PNG_1PX

    def kill(self):
        self.killed = True


def _leg2_session(desktop, session_id="leg2-test-session"):
    return {
        "id": session_id, "status": "working", "events": [],
        "provider": "anthropic", "model": None, "effective_model": None,
        "sandbox_id": "sb-leg2", "stream_url": None,
        "pending_question": None,
        "totals": {"turns": 0, "cost_usd": 0.0, "cost_reported": False},
        "error": None, "_desktop": desktop, "_lock": _threading.Lock(),
        "_screenshots": {}, "_shot_pending": {}, "_slot_released": True,
    }


def _web_pair(session, tool_id, command, cli_content, is_error=False):
    server._ingest_runner_event(session, {
        "kind": "tool", "id": tool_id, "name": "Bash",
        "input": {"command": command}, "summary": "web"})
    result = {"kind": "tool_result", "tool_use_id": tool_id,
              "is_error": is_error, "content": cli_content}
    server._ingest_runner_event(session, result)
    return result


def leg2_server_tests():
    # 1. web-open ok -> headless PNG marker + host, desktop never captured,
    #    audit event host+verb+elapsed only, cost subset accumulated.
    desktop = _Leg2Desktop({_SHOT: _PNG_1PX})
    session = _leg2_session(desktop)
    result = _web_pair(
        session, "w1",
        "python3 archetype-computer.py web-open https://example.com/",
        json.dumps({"ok": True, "action": "web-open",
                    "url": "https://example.com/", "verb": None,
                    "elapsed_ms": 2500, "screenshot": _SHOT}))
    marker = result.get("screenshot") or {}
    assert marker.get("source") == "headless" and marker.get("host") == "example.com", marker
    assert list(session["_screenshots"].keys()) == [1], session["_screenshots"]
    assert desktop.shots == 0, "desktop must not stand in for headless page"
    audit = session["events"][2]
    assert audit == {"kind": "browser_audit", "host": "example.com",
                     "verb": "open", "elapsed_ms": 2500, "ok": True}, audit
    assert server._browser_usage(session) == {
        "browser_seconds": 2.5, "browser_actions": 1}
    print("leg2 case1 ok: headless marker/host, audit, browser subset")

    # 2. web-act type: query string + typed text never reach audit/marker.
    desktop = _Leg2Desktop({_SHOT: _PNG_1PX})
    session = _leg2_session(desktop)
    result = _web_pair(
        session, "w2",
        'python3 archetype-computer.py web-act '
        '"https://Example.com/login?token=SECRETQ" type "#pw" hunter2secret',
        json.dumps({"ok": True, "action": "web-act",
                    "url": "https://example.com/login?token=SECRETQ",
                    "verb": "type", "elapsed_ms": 1000, "screenshot": _SHOT}))
    audit = session["events"][2]
    assert audit["verb"] == "type" and audit["host"] == "example.com", audit
    blob = json.dumps(audit) + json.dumps(result.get("screenshot"))
    assert "SECRETQ" not in blob and "hunter2secret" not in blob, blob
    print("leg2 case2 ok: audit carries host+verb+elapsed, no query/typed text")

    # 3. CLI failure / bad path / unparseable -> NO screenshot, no fallback.
    for tool_id, content in (
        ("f1", json.dumps({"ok": False, "action": "web-open",
                           "url": "https://example.com/", "elapsed_ms": 500,
                           "error": "page did not load"})),
        ("f2", json.dumps({"ok": True, "action": "web-open",
                           "url": "https://example.com/", "elapsed_ms": 500,
                           "screenshot": "/etc/passwd.png"})),
        ("f3", json.dumps({"ok": True, "action": "web-open",
                           "url": "https://example.com/", "elapsed_ms": 500,
                           "screenshot": _SHOT + "/../../secret.png"})),
        ("f4", "not json at all"),
    ):
        desktop = _Leg2Desktop({_SHOT: _PNG_1PX})
        session = _leg2_session(desktop)
        result = _web_pair(
            session, tool_id,
            "python3 archetype-computer.py web-open https://example.com/",
            content)
        assert "screenshot" not in result, (tool_id, result)
        assert desktop.shots == 0, (tool_id, "desktop fallback fired")
        assert session["events"][2]["kind"] == "browser_audit", session["events"]
    print("leg2 case3 ok: failures carry no screenshot, never desktop fallback")

    # 4. Desktop GUI action keeps desktop capture, labeled source desktop.
    desktop = _Leg2Desktop()
    session = _leg2_session(desktop)
    server._ingest_runner_event(session, {
        "kind": "tool", "id": "d1", "name": "Bash",
        "input": {"command": "python3 archetype-computer.py click 10 20"},
        "summary": "click"})
    result = {"kind": "tool_result", "tool_use_id": "d1",
              "is_error": False, "content": "{}"}
    server._ingest_runner_event(session, result)
    assert (result.get("screenshot") or {}).get("source") == "desktop", result
    assert desktop.shots == 1 and len(session["events"]) == 2, session["events"]
    print("leg2 case4 ok: desktop actions labeled source=desktop")

    # 5. Replay rebuilds audit + aggregates at same positions, no shot read.
    desktop = _Leg2Desktop({_SHOT: _PNG_1PX})
    session = _leg2_session(desktop)
    session["_replaying"] = True
    result = _web_pair(
        session, "r1",
        "python3 archetype-computer.py web-open https://example.com/",
        json.dumps({"ok": True, "action": "web-open",
                    "url": "https://example.com/", "elapsed_ms": 3000,
                    "screenshot": _SHOT}))
    assert "screenshot" not in result and desktop.files.reads == [], result
    assert session["events"][2]["kind"] == "browser_audit", session["events"]
    assert server._browser_usage(session) == {
        "browser_seconds": 3.0, "browser_actions": 1}
    print("leg2 case5 ok: replay rebuilds audit/cost, no screenshot read")

    # 6. Takeover route: secret gate, phase validation, natural seq,
    #    duplicate-safe; status/end carry browser subset fields.
    os.environ["APP_SECRET"] = "leg2-test-secret"
    from fastapi.testclient import TestClient
    client = TestClient(server.app)
    headers = {"x-app-secret": "leg2-test-secret"}
    desktop = _Leg2Desktop({_SHOT: _PNG_1PX})
    session = _leg2_session(desktop)
    _web_pair(session, "w9",
              "python3 archetype-computer.py web-open https://example.com/",
              json.dumps({"ok": True, "action": "web-open",
                          "url": "https://example.com/", "elapsed_ms": 1500,
                          "screenshot": _SHOT}))
    server._register_session(session)
    try:
        r = client.post("/api/session/leg2-test-session/takeover",
                        json={"phase": "start"})
        assert r.status_code == 401, r.status_code
        r = client.post("/api/session/nope/takeover",
                        json={"phase": "start"}, headers=headers)
        assert r.status_code == 404, r.status_code
        r = client.post("/api/session/leg2-test-session/takeover",
                        json={"phase": "sideways"}, headers=headers)
        assert r.status_code == 400, r.status_code
        before = len(session["events"])
        r = client.post("/api/session/leg2-test-session/takeover",
                        json={"phase": "start"}, headers=headers)
        assert r.status_code == 200 and r.json()["seq"] == before, r.text
        event = session["events"][before]
        assert event["kind"] == "takeover" and event["actor"] == "human", event
        assert event["phase"] == "start" and event["started_at"] == event["at"], event
        r = client.post("/api/session/leg2-test-session/takeover",
                        json={"phase": "start"}, headers=headers)
        assert r.json().get("duplicate") is True, r.text
        assert len(session["events"]) == before + 1, session["events"]
        r = client.post("/api/session/leg2-test-session/takeover",
                        json={"phase": "end"}, headers=headers)
        assert r.status_code == 200, r.text
        event = session["events"][-1]
        assert event["phase"] == "end" and event["ended_at"] == event["at"], event
        r = client.get("/api/session/leg2-test-session", headers=headers)
        body = r.json()
        assert body["browser_seconds"] == 1.5 and body["browser_actions"] == 1, body
        assert "active_seconds" in body, body
        r = client.post("/api/session/leg2-test-session/end", headers=headers)
        body = r.json()
        assert body["browser_seconds"] == 1.5 and body["browser_actions"] == 1, body
    finally:
        with server._sessions_lock:
            server.agent_sessions.pop("leg2-test-session", None)
    print("leg2 case6 ok: takeover attribution + status/end browser fields")




# --- Battery 2026-12-15 fixes: net-error loads, SPA settle, guard 400,
#     browser-check verb params -------------------------------------------
def _cli_namespace():
    ns = {"__file__": "/tmp/archetype-computer.py", "__name__": "cli_under_test"}
    exec(server.COMPUTER_CLI_PY, ns)
    return ns


class _FakeTime:
    def __init__(self):
        self.now = 1000.0

    def time(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


class _FakeCdp:
    """Scripted _page_probe answers via Runtime.evaluate payloads."""

    def __init__(self, probes):
        self.probes = list(probes)
        self.calls = 0

    def call(self, method, params=None, timeout=30):
        self.calls += 1
        probe = self.probes[min(self.calls - 1, len(self.probes) - 1)]
        return {"result": {"value": json.dumps(probe)}}


def battery_tests():
    ns = _cli_namespace()
    net_error = ns["_net_error_code"]
    # 1. NXDOMAIN interstitial is a failed load with its error code;
    #    a real page mentioning error codes is not.
    assert net_error({
        "u": "https://this-domain-does-not-exist-xyz123.com",
        "x": "This site can’t be reached\nDNS_PROBE_FINISHED_NXDOMAIN",
        "ne": True, "ec": "DNS_PROBE_FINISHED_NXDOMAIN",
    }) == "DNS_PROBE_FINISHED_NXDOMAIN"
    assert net_error({"u": "chrome-error://chromewebdata/", "x": "",
                      "ne": False, "ec": ""}) == "ERR_FAILED"
    assert net_error({
        "u": "https://news.example/story",
        "x": "Explaining ERR_NAME_NOT_RESOLVED and DNS failures",
        "ne": False, "ec": ""}) is None
    assert net_error({"u": "https://example.com", "x": "Example Domain",
                      "ne": False, "ec": ""}) is None
    print("battery case1 ok: net-error interstitial fails, article does not")

    # 2. SPA settle: title-first/empty-text polls must not settle;
    #    stable body text does. Net error returns immediately.
    ns["time"] = _FakeTime()
    spa = {"s": "complete", "t": "Archetype", "u": "https://app.example/",
           "x": "", "ne": False, "ec": ""}
    rendered = dict(spa, x="Welcome back\nSign in")
    cdp = _FakeCdp([spa, spa, spa, rendered, rendered, rendered])
    probe, settled = ns["_wait_page_settled"](cdp, timeout=30)
    assert settled is True and "Welcome back" in probe["x"], (probe, settled)
    assert cdp.calls >= 5, cdp.calls  # waited past the blank frames
    nx = {"s": "complete", "t": "nope.example", "u": "https://nope.example/",
          "x": "This site can’t be reached\nDNS_PROBE_FINISHED_NXDOMAIN",
          "ne": True, "ec": "DNS_PROBE_FINISHED_NXDOMAIN"}
    cdp = _FakeCdp([nx])
    probe, settled = ns["_wait_page_settled"](cdp, timeout=30)
    assert settled is False and net_error(probe) == "DNS_PROBE_FINISHED_NXDOMAIN"
    assert cdp.calls == 1, cdp.calls
    print("battery case2 ok: SPA settle waits for body text, net error fast-fails")

    # 3+4. Endpoint: guard rejections are 400 (never 502); verb params
    #      validated; typed text never echoed.
    os.environ["APP_SECRET"] = "battery-test-secret"
    os.environ["E2B_API_KEY"] = "dummy-e2b-key"
    from fastapi.testclient import TestClient
    client = TestClient(server.app)
    headers = {"x-app-secret": "battery-test-secret"}
    for bad_url in ("https://127.0.0.1/admin", "https://192.168.1.1/",
                    "https://10.0.0.5/", "https://foo.local/",
                    "https://localhost/", "http://example.com/",
                    "https://user:pass@example.com/"):
        r = client.post("/api/desktop/browser-check",
                        json={"url": bad_url, "mode": "headless"},
                        headers=headers)
        assert r.status_code == 400, (bad_url, r.status_code, r.text)
    r = client.post("/api/desktop/browser-check",
                    json={"url": "https://example.com", "mode": "headless",
                          "verb": "explode"}, headers=headers)
    assert r.status_code == 400, r.text
    r = client.post("/api/desktop/browser-check",
                    json={"url": "https://example.com", "mode": "headless",
                          "verb": "click"}, headers=headers)
    assert r.status_code == 400 and "selector" in r.text, r.text
    r = client.post("/api/desktop/browser-check",
                    json={"url": "https://example.com", "mode": "headless",
                          "verb": "type", "selector": "#pw"}, headers=headers)
    assert r.status_code == 400 and "text is required" in r.text, r.text
    r = client.post("/api/desktop/browser-check",
                    json={"url": "https://example.com", "mode": "desktop",
                          "verb": "click", "selector": "a"}, headers=headers)
    assert r.status_code == 400 and "headless" in r.text, r.text
    # Valid verb params pass validation (fails later on missing E2B in
    # this stub env, which is a 502 upstream — not a 400 rejection),
    # and the typed value appears nowhere in the response.
    r = client.post("/api/desktop/browser-check",
                    json={"url": "https://example.com", "mode": "headless",
                          "verb": "type", "selector": "#q",
                          "text": "hunter2secret"}, headers=headers)
    assert r.status_code != 400, r.text
    assert "hunter2secret" not in r.text, r.text
    r = client.post("/api/desktop/browser-check",
                    json={"url": "https://example.com", "mode": "headless",
                          "verb": "profile-state"}, headers=headers)
    assert r.status_code != 400, r.text
    print("battery case3+4 ok: guard=400, verb params validated, text not echoed")


# --- HIGH-1 (2026-12-15): session browser policy enforcement -------
# Reading open, acting allowlisted, sign-in typing human-only,
# safe default deny, strengthened guard, false-success wins.
def high1_tests():
    ns = _cli_namespace()
    # Unit: matching + denial precedence.
    assert ns["_host_matches"]("app.example.com", ["*.example.com"])
    assert ns["_host_matches"]("deep.app.example.com", ["*.example.com"])
    assert not ns["_host_matches"]("example.com", ["*.example.com"])
    assert not ns["_host_matches"]("badexample.com", ["*.example.com"])
    assert not ns["_host_matches"]("example.com.evil.com", ["*.example.com"])
    assert ns["_host_matches"]("example.com", ["example.com"])
    policy = {"act_hosts": ["example.com", "*.example.com"],
              "sign_in_hosts": ["login.example.com", "example.com"]}
    code, _ = ns["_act_denial"]("example.com", "type", policy)
    assert code == "SIGN_IN_HUMAN_ONLY", code  # even when actlisted
    assert ns["_act_denial"]("example.com", "click", policy) is None
    assert ns["_act_denial"]("other.com", "text",
                             {"act_hosts": [], "sign_in_hosts": []}) is None
    code, msg = ns["_act_denial"]("other.com", "click",
                                  {"act_hosts": [], "sign_in_hosts": []})
    assert code == "HOST_NOT_ALLOWLISTED" and "Do not retry" in msg
    # Unit: guard forms.
    for bad in ("http://example.com/", "https://2130706433/",
                "https://0x7f000001/", "https://0177.0.0.1/",
                "https://127.1/", "https://100.64.0.1/",
                "https://224.0.0.1/", "https://192.0.2.1/",
                "https://user:pass@example.com/",
                "https://foo.internal/", "https://example/",
                "https://[::1]/", "https://exa_mple.com/"):
        assert ns["_url_guard"](bad), bad
    assert ns["_url_guard"]("https://example.com/path?q=1") is None
    assert ns["_url_guard"]("https://8.8.8.8/") is None
    assert server._browser_check_url_error("https://2130706433/")
    assert server._browser_check_url_error("https://100.64.0.1/")
    assert server._browser_check_url_error("https://example.com") is None
    # Unit: resolved-private blocked, resolver error defers to Chrome.
    fake_private = lambda h, port, proto=0: [(2, 1, 6, "", ("10.0.0.5", 443))]
    fake_public = lambda h, port, proto=0: [(2, 1, 6, "", ("93.184.216.34", 443))]
    def fake_boom(h, port, proto=0):
        raise OSError("no dns")
    assert ns["_resolved_public"]("example.com", fake_private) is False
    assert ns["_resolved_public"]("example.com", fake_public) is True
    assert ns["_resolved_public"]("example.com", fake_boom) is True
    # Unit: HTTP status from CDP events; blank-unsettled rule.
    events = [
        {"method": "Network.responseReceived",
         "params": {"type": "Document", "response": {"status": 301}}},
        {"method": "Network.responseReceived",
         "params": {"type": "XHR", "response": {"status": 500}}},
        {"method": "Network.responseReceived",
         "params": {"type": "Document", "response": {"status": 404}}},
    ]
    assert ns["_document_http_status"](events) == 404
    assert ns["_document_http_status"](events, since=3) is None
    assert ns["_document_http_status"]([]) is None
    assert ns["_blank_unsettled"](False, "") is True
    assert ns["_blank_unsettled"](False, "  ") is True
    assert ns["_blank_unsettled"](True, "") is False
    assert ns["_blank_unsettled"](False, "hello") is False
    print("high1 case1 ok: match/denial precedence, guard forms, DNS, status, blank")

    # Server: policy normalization + validation.
    assert server._normalize_browser_policy(None) == {
        "act_hosts": [], "sign_in_hosts": []}
    assert server._normalize_browser_policy(
        {"act_hosts": ["*.Example.COM.", "example.com", "example.com"],
         "sign_in_hosts": ["login.example.com"]}) == {
        "act_hosts": ["*.example.com", "example.com"],
        "sign_in_hosts": ["login.example.com"]}
    for bad_policy in ({"act_hosts": ["localhost"]},
                       {"act_hosts": ["*.com"]},
                       {"act_hosts": ["https://example.com"]},
                       {"act_hosts": ["10.0.0.1"]},
                       {"act_hosts": ["*"]},
                       {"sign_in_hosts": ["foo.local"]},
                       {"act_hosts": ["example.com"] * 65}):
        try:
            server._normalize_browser_policy(bad_policy)
            raise AssertionError(bad_policy)
        except ValueError:
            pass
    # Server: policy file write + chmod 444.
    writes, commands = {}, []
    class _Files:
        def write(self, path, data):
            writes[path] = data
    class _Commands:
        def run(self, cmd, timeout=30, **kw):
            commands.append(cmd)
            return type("R", (), {"exit_code": 0, "stdout": "",
                                  "stderr": ""})()
    class _Desktop:
        files = _Files()
        commands = _Commands()
        sandbox_id = "sb-high1"
        def kill(self):
            pass
    server._write_browser_policy(
        _Desktop(), {"act_hosts": ["example.com"], "sign_in_hosts": []})
    written = json.loads(writes[server.BROWSER_POLICY_PATH])
    assert written == {"version": 1, "act_hosts": ["example.com"],
                       "sign_in_hosts": []}, written
    assert any("chmod 444" in c for c in commands), commands
    print("high1 case2 ok: policy normalization, invalid rejected, file+chmod")

    # Endpoints: bad policy is a 400 at create time (secret-gated).
    os.environ["APP_SECRET"] = "high1-test-secret"
    os.environ["E2B_API_KEY"] = "dummy-e2b-key"
    os.environ["ANTHROPIC_API_KEY"] = "dummy-anthropic-key"
    from fastapi.testclient import TestClient
    client = TestClient(server.app)
    headers = {"x-app-secret": "high1-test-secret"}
    r = client.post("/api/session", headers=headers, json={
        "browser_policy": {"act_hosts": ["localhost"]}})
    assert r.status_code == 400, r.text
    r = client.post("/api/runtime-session", headers=headers, json={
        "app_url": "https://app.example.com", "run_token": "t",
        "objective": "x", "organization_id": "org1",
        "browser_policy": {"sign_in_hosts": ["*.com"]}})
    assert r.status_code == 400, r.text
    r = client.post("/api/desktop/browser-check", headers=headers, json={
        "url": "https://2130706433/", "mode": "headless"})
    assert r.status_code == 400, r.text
    assert "HOST_NOT_ALLOWLISTED" in server.ARCHETYPE_HARNESS_PROMPT
    assert "SIGN_IN_HUMAN_ONLY" in server.ARCHETYPE_HARNESS_PROMPT
    print("high1 case3 ok: create-time policy 400s, harness prompt gate")

    # Browser-check policy: synthesized for explicit verb, supplied
    # policy respected exactly. Fake desktop + fake CLI verdicts.
    class _CheckDesktop(_Desktop):
        def __init__(self):
            self.files = _Files()
            self.commands = self
        def run(self, cmd, timeout=30, **kw):
            commands.append(cmd)
            if "archetype-browser-profile-headless" in cmd:
                out = "HEADLESS_PROFILE_PRESENT"
            elif "web-act" in cmd:
                out = json.dumps({"ok": True, "action": "web-act",
                                  "verb": "click", "elapsed_ms": 5})
            elif "web-open" in cmd:
                out = json.dumps({"ok": True, "action": "web-open",
                                  "elapsed_ms": 5})
            else:
                out = json.dumps({"ok": True})
            return type("R", (), {"exit_code": 0, "stdout": out,
                                  "stderr": ""})()
    real_create = server._create_desktop
    server._create_desktop = lambda metadata=None: _CheckDesktop()
    try:
        writes.clear()
        out = server._browser_check(
            "https://example.com/", mode="headless", verb="click",
            selector="a")
        assert out["ok"] is True, out
        assert json.loads(writes[server.BROWSER_POLICY_PATH])[
            "act_hosts"] == ["example.com"], writes
        writes.clear()
        server._browser_check(
            "https://example.com/", mode="headless", verb="click",
            selector="a",
            browser_policy={"act_hosts": [], "sign_in_hosts": []})
        assert json.loads(writes[server.BROWSER_POLICY_PATH])[
            "act_hosts"] == [], writes
        writes.clear()
        server._browser_check("https://example.com/", mode="headless")
        assert json.loads(writes[server.BROWSER_POLICY_PATH])[
            "act_hosts"] == [], writes
    finally:
        server._create_desktop = real_create
    print("high1 case4 ok: browser-check policy synthesis/respect/default")

    # Audit: denial code recorded, typed text never.
    desktop = _Leg2Desktop({})
    session = _leg2_session(desktop)
    _web_pair(session, "h1",
              'python3 archetype-computer.py web-act '
              '"https://example.com/login" type "#pw" hunter2secret',
              json.dumps({"ok": False, "action": "web-act",
                          "url": "https://example.com/login",
                          "verb": "type", "elapsed_ms": 3,
                          "error_code": "SIGN_IN_HUMAN_ONLY",
                          "error": "sign-in is human-only"}))
    audit = session["events"][2]
    assert audit["denied"] == "SIGN_IN_HUMAN_ONLY", audit
    assert "hunter2secret" not in json.dumps(audit), audit
    print("high1 case5 ok: audit carries denial code only")

    # Gate refresh: resumed/recovered sandbox gets current CLI +
    # policy restored from the registry descriptor.
    writes.clear(); commands.clear()
    class _RefreshFiles:
        def read(self, path):
            return json.dumps({"browser_policy": {
                "act_hosts": ["example.com"], "sign_in_hosts": []}})
        def write(self, path, data):
            writes[path] = data
    class _RefreshDesktop:
        files = _RefreshFiles()
        commands = _Commands()
    refresh_session = {"id": "refresh-1", "_desktop": _RefreshDesktop(),
                       "_browser_policy": {"act_hosts": [],
                                           "sign_in_hosts": []}}
    server._refresh_sandbox_browser_gate(refresh_session)
    assert writes[server.COMPUTER_CLI_PATH] == server.COMPUTER_CLI_PY
    assert json.loads(writes[server.BROWSER_POLICY_PATH])[
        "act_hosts"] == ["example.com"], writes
    assert refresh_session["_browser_policy"]["act_hosts"] == ["example.com"]
    print("high1 case5b ok: gate refresh rewrites CLI + restored policy")

    # CLI subprocess: real policy file in HOME gates before Chrome.
    tmp = tempfile.mkdtemp(prefix="browser-policy-test-")
    bindir = os.path.join(tmp, "bin")
    home = os.path.join(tmp, "home")
    os.makedirs(bindir)
    os.makedirs(home)
    cli_path = os.path.join(tmp, "archetype-computer.py")
    with open(cli_path, "w") as fh:
        fh.write(server.COMPUTER_CLI_PY)
    # Chrome that dies on launch: passing the gate surfaces as a
    # launch failure, never as a policy denial.
    write_exe(os.path.join(bindir, "google-chrome-stable"),
              "#!/bin/sh\nexit 1\n")
    env = dict(os.environ, PATH=bindir + ":/usr/bin:/bin", HOME=home)
    policy_path = os.path.join(home, ".archetype-browser-policy.json")

    def set_policy(obj):
        if obj is None:
            if os.path.exists(policy_path):
                os.remove(policy_path)
        else:
            with open(policy_path, "w") as fh:
                fh.write(obj if isinstance(obj, str) else json.dumps(obj))

    # No policy: act denied, text read passes the gate.
    set_policy(None)
    code, out = run_cli(cli_path, env, "web-act",
                        "https://example.com/", "click", "a")
    assert code == 2 and out["error_code"] == "HOST_NOT_ALLOWLISTED", out
    assert isinstance(out.get("elapsed_ms"), int), out
    code, out = run_cli(cli_path, env, "web-act",
                        "https://example.com/", "text", "h1")
    assert out.get("error_code") != "HOST_NOT_ALLOWLISTED", out
    # web-open cannot smuggle a verb.
    code, out = run_cli(cli_path, env, "web-open",
                        "https://example.com/", "click", "a")
    assert code == 2 and out["ok"] is False, out
    # Corrupt policy: still deny (safe default).
    set_policy("{not json")
    code, out = run_cli(cli_path, env, "web-act",
                        "https://example.com/", "click", "a")
    assert out["error_code"] == "HOST_NOT_ALLOWLISTED", out
    # Allowlisted + sign-in listed: click passes gate, type denied.
    set_policy({"act_hosts": ["example.com"],
                "sign_in_hosts": ["example.com"]})
    code, out = run_cli(cli_path, env, "web-act",
                        "https://example.com/", "type", "#pw", "hunter2secret")
    assert code == 2 and out["error_code"] == "SIGN_IN_HUMAN_ONLY", out
    assert "hunter2secret" not in json.dumps(out), out
    code, out = run_cli(cli_path, env, "web-act",
                        "https://example.com/", "click", "a")
    assert out.get("error_code") not in (
        "HOST_NOT_ALLOWLISTED", "SIGN_IN_HUMAN_ONLY"), out
    # Wildcard: subdomains only.
    set_policy({"act_hosts": ["*.example.com"], "sign_in_hosts": []})
    code, out = run_cli(cli_path, env, "web-act",
                        "https://example.com/", "click", "a")
    assert out["error_code"] == "HOST_NOT_ALLOWLISTED", out
    code, out = run_cli(cli_path, env, "web-act",
                        "https://app.example.com/", "click", "a")
    assert out.get("error_code") != "HOST_NOT_ALLOWLISTED", out
    print("high1 case6 ok: CLI file gate deny/allow/sign-in/wildcard/read")


if __name__ == "__main__":
    main()
