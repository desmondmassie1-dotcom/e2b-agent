#!/usr/bin/env python3
"""Stub test for sandbox-computer-v3 browser launch (COMPUTER_CLI_PY).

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
    print("case4 ok: web-open URL guard blocks private/file/dash schemes")
    print("ALL BROWSER CLI TESTS PASS")


if __name__ == "__main__":
    main()
