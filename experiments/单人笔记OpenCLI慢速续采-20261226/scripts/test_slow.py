"""离线测试。用合成结果验证限速、停机和文件核对，不访问小红书。"""
import json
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
        for phase in ("stopped", "attempt"):
            events = [{"phase": "pilot_complete"}, {"phase": phase}]
            with self.assertRaisesRegex(slow.Halt, "requires_recovery"):
                slow.can_continue("run", events, False)


if __name__ == "__main__":
    unittest.main()
