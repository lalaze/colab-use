"""Offline tests for how `h3 up` queues for a GPU: a scripted `colab`, a fake clock, no network."""

from __future__ import annotations

import contextlib
import importlib.machinery
import importlib.util
import io
import os
import pathlib
import signal
import subprocess
import sys
import tempfile
import textwrap
import time
import types
import unittest
from unittest import mock

ROOT = pathlib.Path(__file__).resolve().parent.parent

# Last lines the real CLI (0.8.0) printed for each failure, 2026-12-22.
_POOL = "HTTPSConnectionPool(host='colab.research.google.com', port=443): Max retries exceeded with url: /tun/m/assign"
SSL_DROP = f"requests.exceptions.SSLError: {_POOL} (Caused by SSLError(SSLEOFError(8, 'UNEXPECTED_EOF_WHILE_READING')))\n"
PROXY_DOWN = f"requests.exceptions.ProxyError: {_POOL} (Caused by ProxyError('Unable to connect to proxy'))\n"
LOGIN_PROMPT = "To authorize colab-cli, visit this URL in any browser:\nEnter the authorization code: \nAborted.\n"
BUSY = "colab_cli.client.ColabRequestError: Failed to issue request POST https://colab/tun/m/assign: Service Unavailable\n"
GATEWAY_TIMEOUT = BUSY.replace("Service Unavailable", "Gateway Timeout")
REFRESH_LOG = "2026-12-22 04:50:24,053 - colab_cli.auth - WARNING - Failed to refresh token: "
REFRESH_OFFLINE = REFRESH_LOG + "HTTPSConnectionPool(host='oauth2.googleapis.com', port=443): Max retries exceeded\n"
REFRESH_REFUSED = REFRESH_LOG + "('invalid_grant: Bad Request', {'error': 'invalid_grant'})\n"
# The request timed out, then the CLI's own lookup of it failed too.
LOST_THEN_BUSY = ("requests.exceptions.ReadTimeout: HTTPSConnectionPool: Read timed out.\n\n"
                  "During handling of the above exception, another exception occurred:\n\n" + BUSY.replace("POST", "GET"))
REFUSED = "[colab] Allocation refused (precondition failed).\n"
NOT_ENTITLED = "[colab] Backend rejected accelerator 'G4'.\n"

HELD = 70  # one `colab new` on a busy A100: two requests that Colab holds for 30 s each, plus overhead


def _load_h3():
    loader = importlib.machinery.SourceFileLoader("h3_cli_queue_test", str(ROOT / "h3"))
    mod = importlib.util.module_from_spec(importlib.util.spec_from_loader("h3_cli_queue_test", loader))
    loader.exec_module(mod)
    return mod


class Output(io.StringIO):
    def reconfigure(self, **_):
        pass


class FakeColab:
    """The Colab account as h3 sees it. `answers` are the A100 results in order: (error output, seconds) or "ok";
    the last one repeats. G4 is never allowed, like on the real account."""

    def __init__(self, answers, sessions_down_until: float = 0, orphan_at: float | None = None,
                 login_broken: tuple[float, float, str] = (0, 0, "")):
        self.now = 0.0
        self.answers = list(answers)
        self.sessions_down_until = sessions_down_until
        self.orphan_at = orphan_at
        self.login_broken = login_broken  # from, until, what the CLI logs about it
        self.a100: list[tuple[float, float]] = []  # (start, end) of every A100 request
        self.g4 = 0
        self.vm_checks: list[float] = []  # when the account's VM list was read successfully

    def sleep(self, seconds):
        self.now += seconds

    def __call__(self, *args, **_):
        logs = args[0] == "--logtostderr"
        cmd, *args = args[1:] if logs else args

        def done(rc=0, out="", err=""):
            return subprocess.CompletedProcess([cmd, *args], rc, out, err)

        if cmd == "status":
            return done(out="[colab] No active sessions.\n")
        since, until, reason = self.login_broken
        if cmd in ("new", "sessions") and since <= self.now < until:
            self.now += 1
            return done(1, err=(reason if logs else "") + LOGIN_PROMPT)
        if cmd == "sessions":
            if self.now < self.sessions_down_until:
                return done(1, err=PROXY_DOWN)
            self.vm_checks.append(self.now)
            if self.orphan_at is not None and self.now >= self.orphan_at:
                return done(out="[?] gpu-a100-lost | A100 | GPU\n")
            return done(out="[colab] No active sessions found on server.\n")
        if cmd != "new":
            return done()
        if args[args.index("--gpu") + 1] == "G4":
            self.g4 += 1
            return done(1, err=NOT_ENTITLED)
        answer = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        start = self.now
        out, seconds = ("", 3) if answer == "ok" else answer
        self.now += seconds
        self.a100.append((start, self.now))
        return done(0 if answer == "ok" else 1, err=out)


class TestQueue(unittest.TestCase):
    def up(self, account: FakeColab, *args: str) -> tuple[bool, str]:
        """Run `h3 up ARGS` against the fake account -> (got a GPU, everything printed)."""
        config = tempfile.TemporaryDirectory()
        self.addCleanup(config.cleanup)
        with mock.patch.dict(os.environ, XDG_CONFIG_HOME=config.name):
            mod, out = _load_h3(), Output()
        clock = types.SimpleNamespace(sleep=account.sleep, monotonic=lambda: account.now, strftime=time.strftime)
        with mock.patch.object(mod, "colab", account), mock.patch.object(mod, "time", clock), \
                mock.patch.object(mod, "remote_exec", lambda *a, **k: ([], {})), \
                mock.patch.object(sys, "argv", ["h3", "up", *args]), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            try:
                mod.main()
            except SystemExit as e:
                self.assertNotEqual(e.code, 0)
                return False, out.getvalue()
        return True, out.getvalue()

    def test_dropped_connection_keeps_the_place_in_the_queue(self):
        for name, error in (("ssl", SSL_DROP), ("proxy", PROXY_DOWN)):
            with self.subTest(name):
                account = FakeColab([(BUSY, HELD), (error, 1), "ok"])
                ok, out = self.up(account)
                self.assertTrue(ok, out)
                self.assertEqual(len(account.a100), 3)

    def test_lost_request_is_checked_after_colab_must_have_answered_it(self):
        for name, error in (("ssl", SSL_DROP), ("timeout hidden behind a 503", LOST_THEN_BUSY),
                            ("gateway timeout", GATEWAY_TIMEOUT)):
            with self.subTest(name):
                account = FakeColab([(error, 1), "ok"])
                self.assertTrue(self.up(account)[0])
                (_, lost), (retry, _) = account.a100
                checks = [t for t in account.vm_checks if lost + 32 <= t <= retry]  # slowest 503 so far: 31.4 s
                self.assertTrue(checks, f"lost at {lost}, retried at {retry}, checked at {account.vm_checks}")

    def test_vm_assigned_to_a_lost_request_stops_the_queue(self):
        account = FakeColab([(SSL_DROP, 1), "ok"], orphan_at=30)
        ok, out = self.up(account)
        self.assertFalse(ok)
        self.assertEqual(len(account.a100), 1)
        self.assertIn("gpu-a100-lost", out)

    def test_ten_minute_outage_is_waited_out(self):
        account = FakeColab([(SSL_DROP, 1), "ok"])
        account.sessions_down_until = 600
        ok, out = self.up(account)
        self.assertTrue(ok, out)
        self.assertGreaterEqual(account.a100[1][0], 600)

    def test_endless_outage_ends_with_the_wait_and_never_asks_twice(self):
        account = FakeColab([(SSL_DROP, 1)], sessions_down_until=float("inf"))
        ok, _ = self.up(account, "--wait", "20m")
        self.assertFalse(ok)
        self.assertEqual(len(account.a100), 1)
        self.assertAlmostEqual(account.now, 20 * 60, delta=60)

    def test_default_wait_is_90_minutes_of_back_to_back_requests(self):
        account = FakeColab([(BUSY, HELD)])
        ok, out = self.up(account)
        self.assertFalse(ok)
        self.assertAlmostEqual(account.now, 90 * 60, delta=HELD)
        idle = [b[0] - a[1] for a, b in zip(account.a100, account.a100[1:])]
        self.assertLessEqual(max(idle), 1)
        self.assertEqual(account.g4, 1)
        self.assertNotIn("H100", out)

    def test_instant_refusals_are_spaced_out(self):
        account = FakeColab([(REFUSED, 1)])
        self.assertFalse(self.up(account, "--wait", "10m")[0])
        self.assertLessEqual(len(account.a100), 10 * 60 / 30 + 1)

    def test_token_refresh_failing_through_an_outage_is_waited_out(self):
        account = FakeColab([(BUSY, HELD), "ok"], login_broken=(60, 660, REFRESH_OFFLINE))
        ok, out = self.up(account)
        self.assertTrue(ok, out)
        self.assertGreaterEqual(account.a100[1][0], 660)

    def test_refused_login_stops_early_and_says_how_to_log_in(self):
        for name, first in (("while asking for a GPU", (BUSY, HELD)), ("while checking a lost request", (SSL_DROP, 1))):
            with self.subTest(name):
                account = FakeColab([first, "ok"], login_broken=(2, float("inf"), REFRESH_REFUSED))
                ok, out = self.up(account)
                self.assertFalse(ok)
                self.assertLess(account.now, 5 * 60)
                self.assertIn("colab usage", out)
                self.assertIn("colab sessions", out)


class TestHiddenPrompt(unittest.TestCase):
    def test_login_prompt_nobody_can_see_does_not_hang(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake = pathlib.Path(tmp) / "colab"
            fake.write_text(textwrap.dedent(f"""\
                #!{sys.executable}
                import sys
                if "new" in sys.argv:
                    input("Enter the authorization code: ")
                print("[colab] No active sessions.")
            """), encoding="utf-8")
            fake.chmod(0o755)
            env = {**os.environ, "PATH": f"{tmp}{os.pathsep}{os.environ['PATH']}", "XDG_CONFIG_HOME": tmp}
            p = subprocess.Popen([sys.executable, str(ROOT / "h3"), "up", "--wait", "0"], env=env, text=True,
                                 stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            try:
                self.assertNotEqual(p.wait(timeout=8), 0)
            finally:
                p.kill()
                p.communicate()


class TestOneUpPerSession(unittest.TestCase):
    """Real `h3 up` processes against a fake `colab` whose `new` hangs until the test lets go, like a busy Colab."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = pathlib.Path(tmp.name)
        self.asked = self.root / "asked"  # one line per GPU request: the session it was for
        self.asked.touch()
        fake = self.root / "colab"
        fake.write_text(textwrap.dedent(f"""\
            #!{sys.executable}
            import pathlib, sys, time
            root = pathlib.Path({str(self.root)!r})
            if sys.argv[1] == "new":
                with open(root / "asked", "a") as f:
                    f.write(sys.argv[3] + "\\n")
                deadline = time.monotonic() + 10
                while not (root / "let-go").exists() and time.monotonic() < deadline:
                    time.sleep(0.02)
                sys.exit("[colab] Allocation refused (precondition failed).")
            print("[colab] No active sessions.")
        """), encoding="utf-8")
        fake.chmod(0o755)
        self.addCleanup((self.root / "let-go").touch)

    def start(self, session: str) -> subprocess.Popen:
        env = {**os.environ, "PATH": f"{self.root}{os.pathsep}{os.environ['PATH']}", "XDG_CONFIG_HOME": str(self.root)}
        p = subprocess.Popen([sys.executable, str(ROOT / "h3"), "-s", session, "up", "--gpu", "A100", "--wait", "0"],
                             env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        self.addCleanup(p.communicate)
        self.addCleanup(p.kill)
        return p

    def wait_asked(self, *sessions: str):
        deadline = time.monotonic() + 8
        while (asked := self.asked.read_text().split()) != list(sessions):
            self.assertLess(time.monotonic(), deadline, f"GPU requests: {asked}, expected {sessions}")
            time.sleep(0.02)

    def test_second_up_is_turned_away_without_asking_for_a_gpu(self):
        first = self.start("h3")
        self.wait_asked("h3")
        second = self.start("h3")
        out, _ = second.communicate(timeout=8)
        self.assertEqual(second.returncode, 75, out)
        self.assertIn(str(first.pid), out)
        self.assertEqual(self.asked.read_text().split(), ["h3"])

    def test_other_session_names_queue_side_by_side(self):
        self.start("h3")
        self.wait_asked("h3")
        self.start("a/b")
        self.wait_asked("h3", "a/b")

    def test_killed_up_does_not_block_the_next_one(self):
        first = self.start("h3")
        self.wait_asked("h3")
        first.send_signal(signal.SIGKILL)  # its `colab new` child lives on
        first.wait()
        self.start("h3")
        self.wait_asked("h3", "h3")


if __name__ == "__main__":
    unittest.main()
