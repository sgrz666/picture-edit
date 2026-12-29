import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
import resume as r

s = r.slow


def candidates(n):
    return [dict(note_id=f"{i:024x}", normalized_url=f"https://www.xiaohongshu.com/explore/{i:024x}?xsec_token=test")
            for i in range(n)]


class Test(unittest.TestCase):
    def test_intervals(self):
        for i, lo in [(1,60), (20,960), (21,60), (40,960)]:
            self.assertTrue(lo <= s.delay(i) <= lo+10)
        self.assertEqual(s.RETRY_DELAYS, (60,120))
        self.assertEqual(s.COMMAND_TIMEOUT, 300)

    def test_restriction_priority(self):
        parse = r.retry_media_error(s.parse_result)
        for reason in ["CAPTCHA", "SECURITY_BLOCK", "HTTP 429", "登录后查看", "安全验证"]:
            with self.assertRaises(s.Halt):
                parse(SimpleNamespace(stdout="[]",stderr=reason+" TIMEOUT",returncode=1))
        with self.assertRaises(s.NetworkTimeout):
            parse(SimpleNamespace(stdout='[{"status":"failed"}]',stderr="",returncode=0))

    def test_mixed_retry_budget(self):
        timeout = SimpleNamespace(stdout="",stderr="ETIMEDOUT",returncode=1)
        partial = SimpleNamespace(stdout='[{"status":"failed"}]',stderr="",returncode=0)
        dest = Mock()
        dest.glob.return_value = []
        cli = SimpleNamespace(NODE="node", OPENCLI_JS="cli")
        with (patch.object(Path,"__truediv__",return_value=dest), patch.object(s,"sleep_until"),
              patch.object(s,"event") as events, patch.object(s,"parse_result",r.retry_media_error(s.parse_result)),
              patch.object(s.subprocess,"run",side_effect=[timeout,partial,timeout]) as cmd):
            self.assertIsNone(s.fetch_note(cli,{},63,"example","test"))
        self.assertEqual(cmd.call_count,3)
        self.assertEqual([x.kwargs["wait_sec"] for x in events.call_args_list if x.args[0]=="retry"],[60,120])
        self.assertEqual(events.call_args.args[0],"deferred")

    def simulate(self, fetch, stop=None):
        with (patch.object(r, "discover", return_value=candidates(450)),
              patch.object(s, "fetch_note", side_effect=fetch) as call,
              patch.object(s, "sleep_until"), patch.object(s, "history",return_value=[]),
              patch.object(s, "event") as events):
            if stop:
                with self.assertRaisesRegex(s.Halt, stop):
                    r.process(None,None,set(),r.collect.KEYWORDS[3])
            else:
                r.process(None,None,set(),r.collect.KEYWORDS[3])
            return [c.args[2] for c in call.call_args_list], [c.args[0] for c in events.call_args_list]

    def test_exact_limit(self):
        seq, events = self.simulate(lambda *a: (Path("sample"),{}))
        self.assertEqual(seq,list(range(63,501)))
        self.assertEqual(events[:3],["accepted","accepted","pilot_complete"])
        self.assertEqual(events[-1],"complete")

    def test_stop(self):
        seq, _ = self.simulate([(Path("sample"),{}),s.Halt("CAPTCHA")],"CAPTCHA")
        self.assertEqual(seq,[63,64])

    def test_ordinary_failures_continue(self):
        seq, _ = self.simulate([(Path("sample"),{})]*2+[None]*3+[s.Halt("CAPTCHA")],"CAPTCHA")
        self.assertEqual(seq,[63,64,65,66,67,68])

    def test_search_empty_and_risk(self):
        def proc(stdout, stderr="", code=0):
            return SimpleNamespace(stdout=stdout, stderr=stderr, returncode=code)
        self.assertEqual(r.search_rows(proc("[]")), [])
        self.assertEqual(r.search_rows(proc("", "EMPTY_RESULT", 1)), [])
        for note in ("CAPTCHA","HTTP 429","登录后查看","SECURITY_BLOCK","安全验证"):
            with self.assertRaises(s.Halt):
                r.search_rows(proc("[]", "EMPTY_RESULT " + note, 1))
        with self.assertRaisesRegex(s.Halt, "invalid_search_payload"):
            r.search_rows(proc("{}"))

    def test_continue_after_empty(self):
        with (patch.object(s, "sleep_until"), patch.object(s,"event") as events,
              patch.object(r,"discover",side_effect=[[],candidates(450)]) as search,
              patch.object(s,"fetch_note",return_value=(Path("sample"),{})) as download):
            r.process(None,None,set(),r.NEXT_KEY,86)
        self.assertEqual([call.args[2] for call in search.call_args_list],["女生街拍全身写真","江边人像写真"])
        self.assertEqual([call.args[2] for call in download.call_args_list], list(range(87,501)))
        self.assertEqual(events.call_args.args[0],"complete")

    def test_checkpoint_changed(self):
        with patch.object(Path, "read_bytes", return_value=b"changed"):
            with self.assertRaisesRegex(s.Halt,"checkpoint_changed"):
                r.checkpoint(set())

    def test_search_timeout_with_verification(self):
        import subprocess
        import sys
        exc = subprocess.TimeoutExpired(["fake"], 300, stderr=b"CAPTCHA")
        with (patch.dict(sys.modules, {"batch_xhs_download": Mock()}),
              patch.object(s.subprocess, "run", side_effect=exc) as cmd):
            with self.assertRaisesRegex(s.Halt, "CAPTCHA"):
                r.discover(Mock(), {}, "test", set())
            self.assertEqual(cmd.call_count, 1)

    def test_dedupe(self):
        items = candidates(2)
        seen = {items[0]["note_id"]}
        _, result = r.collect.screen([dict(title="单人写真",url=i["note_id"]) for i in items*2],
                                     seen,lambda url: (url,"explore",url))
        self.assertEqual([i["note_id"] for i in result],[items[1]["note_id"]])


if __name__ == "__main__":
    unittest.main()
