"""离线测试。用合成结果验证限速、停机和文件核对，不访问小红书。"""
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch, Mock

import slow

NOTE = "1234567890abcdef12345678"
URL = "https://www.xiaohongshu.com/search_result/" + NOTE + "?xsec_token=example%3D"
SUCCESS = [{"index": 1, "type": "image", "status": "success"}]


def result(rows, stderr="", code=0):
    return SimpleNamespace(stdout=json.dumps(rows), stderr=stderr, returncode=code)


class TestSlow(unittest.TestCase):
    def test_link(self):
        self.assertEqual(slow.checked_url(NOTE, URL), URL)
        for bad in (URL.replace(NOTE, "f"*24), URL.replace("www.", "other."),
                    URL.split("?")[0], URL + "&xsec_token=1", URL + "\n"):
            with self.assertRaises(slow.Halt):
                slow.checked_url(NOTE, bad)

    def test_wait(self):
        for n in (1, 2, 19, 20, 21, 40, 410):
            minimum = 950 if n % 20 == 0 else 50
            with patch.object(slow.random, "uniform", return_value=0):
                self.assertEqual(slow.delay(n), minimum)
            with patch.object(slow.random, "uniform", return_value=20) as uniform:
                self.assertEqual(slow.delay(n), minimum + 20)
                uniform.assert_called_once_with(0, 20)

    def test_resume_due(self):
        self.assertEqual(slow.resume_due([]), 0)
        for n, rest in ((1, 0), (20, 900)):
            for seconds, expected in ((90, 50), (105, 60), (120, 70), (58, 58)):
                last = dict(timestamp=1000, next_at=1000 + rest + seconds)
                self.assertEqual(slow.resume_due([last] * n), 1000 + rest + expected)

    def test_security_blocks_before_success(self):
        for warning in ("300013", "SECURITY_BLOCK", "HTTP 429", "请完成验证", "CAPTCHA",
                        "NEED_LOGIN", "RATE_LIMITED", "BROWSER_CONNECT"):
            with self.assertRaises(slow.Halt):
                slow.parse_result(result(SUCCESS, warning))

    def test_partial_fails(self):
        for p in (result([]), result([*SUCCESS, {"status": "failed"}]), result(SUCCESS, code=1)):
            with self.assertRaises(slow.Halt):
                slow.parse_result(p)
        self.assertEqual(slow.parse_result(result(SUCCESS)), SUCCESS)

    def test_wrong_folder(self):
        output = Mock()
        output.__truediv__ = Mock(return_value=Mock(is_dir=Mock(return_value=False)))
        with self.assertRaisesRegex(slow.Halt, "unexpected_note"):
            slow.verify(output, NOTE, SUCCESS)

    def test_pause(self):
        with patch.object(slow, "STOP", Path(__file__)):
            with self.assertRaisesRegex(slow.Halt, "paused"):
                slow.sleep_until(0)

    def test_pilot_required(self):
        with self.assertRaisesRegex(slow.Halt, "pilot_required"):
            slow.can_continue("run", [{"phase": "accepted"}], False)
        slow.can_continue("run", [{"phase": "pilot_complete"}], False)

    def test_no_automatic_restart(self):
        for phase in ("stopped", "attempt", "retry"):
            events = [{"phase": "pilot_complete"}, {"phase": phase}]
            with self.assertRaisesRegex(slow.Halt, "requires_recovery"):
                slow.can_continue("run", events, False)


class Retry(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.old = SimpleNamespace(NODE="node", OPENCLI_JS="cli")
        self.run = Mock()
        self.wait = Mock()
        self.clock = Mock(return_value=1000)
        for target in (
            patch.object(slow, "OUTPUT", self.folder),
            patch.object(slow, "LOG", self.folder/"events.jsonl"),
            patch.object(slow.subprocess, "run", self.run),
            patch.object(slow.time, "time", self.clock),
            patch.object(slow, "sleep_until", self.wait),
            patch.object(slow, "verify", return_value={"status": "verified"}),
        ):
            target.start()
            self.addCleanup(target.stop)

    def fetch(self, outcomes):
        self.run.side_effect = outcomes
        return slow.fetch_note(self.old, {}, 387, NOTE, URL)

    def test_command_then_media_timeout(self):
        dest, _ = self.fetch([
            result([], "TIMEOUT: xiaohongshu download timed out after 300s " + URL, 75),
            result([{"status": "failed", "size": "This operation was aborted"}]),
            result(SUCCESS)])
        events = slow.history()
        retries = [r for r in events if r["phase"] == "retry"]
        self.assertEqual([r["wait_sec"] for r in retries], [60, 120])
        self.assertEqual([r["reason"] for r in retries], ["command_timeout", "media_timeout"])
        self.assertEqual(len({e["attempt"] for e in events}), 3)
        self.assertEqual(dest.name, events[-1]["attempt"])
        self.assertEqual(self.run.call_args.kwargs["timeout"], 360)
        self.assertNotIn("xsec_token", slow.LOG.read_text(encoding="utf-8"))

    def test_risk_wins_over_timeout(self):
        with self.assertRaisesRegex(slow.Halt, "http_restricted"):
            self.fetch([result([], "ETIMEDOUT HTTP 429", 75)])
        self.assertEqual(self.run.call_count, 1)
        self.assertEqual(slow.history()[-1]["phase"], "failed")

    def test_timeout_with_captcha(self):
        for code in ["CAPTCHA", "请完成验证"]:
            with self.assertRaisesRegex(slow.Halt, code):
                self.fetch([subprocess.TimeoutExpired("node", 360, stderr=code.encode())])
        self.assertEqual(self.run.call_count, 2)
        self.assertEqual(slow.history()[-1]["reason"], "请完成验证")

    def test_exhaustion_is_not_success(self):
        self.assertIsNone(self.fetch([subprocess.TimeoutExpired("node", 360),
                                      result([], "ETIMEDOUT", 1), result([], "network timeout", 1)]))
        self.assertEqual(slow.history()[-1]["phase"], "deferred")
        self.assertEqual(self.run.call_count, 3)

    def test_non_timeout_stops(self):
        with self.assertRaisesRegex(slow.Halt, "incomplete_download"):
            self.fetch([result([{"status": "failed", "size": "HTTP 404"}])])
        self.assertEqual(self.run.call_count, 1)

    def test_resume_with_gap(self):
        pending = [(387, "a", "url1"), (388, "b", "url2"), (389, "c", "url3")]
        done = [dict(seq=388, nid="b")]
        self.assertEqual(slow.outstanding(pending, done), [pending[0], pending[2]])
        with self.assertRaises(slow.Halt):
            slow.outstanding(pending, done*2)


if __name__ == "__main__":
    unittest.main()
