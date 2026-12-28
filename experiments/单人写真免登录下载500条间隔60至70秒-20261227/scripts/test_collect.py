from contextlib import contextmanager
from pathlib import Path
import unittest
from unittest.mock import AsyncMock, Mock, patch

import collect as c
import check


@contextmanager
def memory_run():
    root = Path("mock-output")
    ledger = {}

    def record(path, **row):
        ledger.setdefault(path, []).append(dict(utc=c.stamp(), **row))

    def read(name, base):
        return ledger.get(base/name, [])

    with (patch.object(c, "OUT", root), patch.object(check, "OUT", root),
          patch.object(c, "append", record), patch.object(c, "rows", read), patch.object(check, "rows", read),
          patch.object(Path, "read_text", return_value="[]"), patch.object(Path, "exists", return_value=False),
          patch.object(Path, "mkdir")):
        yield root


class Tests(unittest.IsolatedAsyncioTestCase):
    def test_screen(self):
        def link(url):
            return (url, "explore", url) if url else None

        counts, batch = c.screen([
            dict(title="单人写真", url="old"), dict(title="日系写真", url="new"),
            dict(title="日系写真", url="new"), dict(title="双人写真", url="reject"),
            dict(title="AI写真提示词", url="ai"), dict(title="人像摄影", url="")],
            {"old"}, link)
        self.assertEqual(counts, {"duplicate":2,"rejected_title":2,"invalid":1})
        self.assertEqual([x["note_id"] for x in batch], ["new"])

    def test_outcome(self):
        dl = Mock()
        dl.detect_risk_control.return_value = None
        row = dict(id_match=True, status="verified", complete_album=True)
        self.assertIsNone(c.outcome(row, {"page_http":200}, dl))
        self.assertEqual(c.outcome(row, {"page_http":200, "blocked":True}, dl), "risk_control")
        self.assertEqual(c.outcome(dict(row, complete_album=False), {"page_http":200}, dl), "album_incomplete")
        self.assertEqual(c.outcome(row, {"page_http":302, "redirect":"404"}, dl), "not_found")
        self.assertEqual(c.outcome(row, {"page_http":404}, dl), "not_found")
        self.assertEqual(c.outcome(row, {"page_http":302, "redirect":"404",
                           "redirect_error_code":300013}, dl), "risk_control")
        self.assertEqual(c.outcome(row, {"page_http":302, "redirect":"other"}, dl), "unknown_redirect")

    async def test_latched_block(self):
        dl = Mock()
        dl.detect_risk_control.return_value = None
        client = Mock()
        transport = client.request = AsyncMock(return_value=Mock(status_code=302,
            headers={"location":"/website-login/error?error_code=300013"}))
        stats = {}
        c.monitor(client, stats, "page", dl)
        for _ in range(2):
            with self.assertRaises(c.Stop):
                await client.request("GET", "test")
        self.assertEqual(transport.await_count, 1)

    async def scenario(self, block):
        with memory_run() as out:
            stats = {}
            dl = Mock()
            dl.detect_risk_control.return_value = None

            async def serve(api, item, folder):
                stats["page_http"] = 200
                if block and item["note_id"]=="1":
                    stats["blocked"]=True
                return dict(status="verified", complete_album=True, id_match=True, images_verified=1)
            dl.download_one_note = AsyncMock(side_effect=serve)
            queue = [dict(note_id=str(i)) for i in range(5)]
            totals = dict(attempts=0,albums=0,images=0,videos=0)
            with (patch.object(c, "OUT", out), patch.object(c, "TARGET", 3),
                  patch.object(c,"discover",return_value=queue), patch.object(c,"wait_until",new_callable=AsyncMock)):
                if block:
                    with self.assertRaisesRegex(c.Stop, "risk_control"):
                        await c.collect(None, stats, None, dl, totals)
                else:
                    await c.collect(None, stats, None, dl, totals)
            records = c.rows("results.jsonl", out)
            self.assertEqual(len(records), 2 if block else 3)
            self.assertEqual(dl.download_one_note.await_count,len(records))
            self.assertTrue(all(60<=r["wait_sec"]<=70 for r in records[:-1]))
            self.assertEqual(records[-1]["wait_sec"],0)

    async def test_stop_before_next(self):
        await self.scenario(True)

    async def test_limit(self):
        await self.scenario(False)

    async def simulate(self, responses, target, stop=None):
        with memory_run() as root:
            stats = {}
            dl = Mock()
            dl.detect_risk_control.return_value = None
            replies = iter(responses)
            paths = []

            async def serve(api, item, folder):
                paths.append(folder.name)
                value = next(replies)
                stats["page_http"] = 200
                if value == "timeout":
                    raise TimeoutError()
                if value == "risk":
                    stats["blocked"] = True
                if value == "404":
                    stats.update(page_http=302, redirect="404")
                if value == "cdn":
                    stats["cdn_http_codes"] = [503]
                return dict(note_id=item["note_id"], id_match=True, status="verified",
                            complete_album=value != "partial", images_verified=4)

            dl.download_one_note = serve
            totals = dict(attempts=0,albums=0,images=0,videos=0,skipped=0)
            queue = [dict(note_id=str(i)) for i in range(target+1)]
            with (patch.object(c,"OUT",root), patch.object(c,"TARGET",target),
                  patch.object(c,"discover",return_value=queue), patch.object(c,"wait_until",new_callable=AsyncMock)):
                if stop:
                    with self.assertRaisesRegex(c.Stop, stop):
                        await c.collect(None,stats,None,dl,totals,Mock())
                else:
                    await c.collect(None,stats,None,dl,totals,Mock())
            results = c.rows("results.jsonl",root)
            retries = c.rows("retries.jsonl",root)
            self.assertEqual(len(results)+len(retries), len(paths))
            self.assertTrue(all(60 <= r["wait_sec"] <= 70 for r in retries+results[:-1]))
            self.assertEqual(len(c.rows("attempts.jsonl",root)),len(results))
            return totals, results, paths

    async def test_retry_then_success(self):
        totals, results, paths = await self.simulate(["timeout","partial","ok"],1)
        self.assertEqual(paths,["images","images_try2","images_try3"])
        self.assertEqual(results[0]["trial"],3)
        self.assertEqual(totals,dict(attempts=1,albums=1,images=4,videos=0,skipped=0))

    async def test_exhaust_then_continue_and_reset(self):
        totals, results, _ = await self.simulate(["cdn"]*3+["404","ok","404","404","ok"],6)
        self.assertEqual([r["streak"] for r in results],[1,2,0,1,2,0])
        self.assertEqual((totals["albums"],totals["skipped"],totals["videos"]),(2,4,0))

    async def test_three_distinct_notes(self):
        totals, _, paths = await self.simulate(["404","timeout","timeout","timeout","404"],5,
                                               "three_consecutive_failures")
        self.assertEqual(len(paths),5)
        self.assertEqual(totals["skipped"],3)

    async def test_risk_on_retry(self):
        totals, results, paths = await self.simulate(["timeout","risk"],4,"risk_control")
        self.assertEqual(len(paths),2)
        self.assertEqual(results[0]["stop"],"risk_control")
        self.assertEqual(totals["skipped"],0)

    def test_resume_gate(self):
        prior = dict(running=False,stop_reason="page_error",attempts=25,results=25,
                     albums=22,videos=2,images=219,target=500)
        last = dict(stop="page_error",page_http=302,redirect="404",error_code=None)
        with (memory_run(), patch.object(Path,"mkdir",side_effect=[None,FileExistsError]),
              patch.object(c,"check",return_value=prior),patch.object(c,"rows",return_value=[last])):
            last["error_code"] = 300013
            with self.assertRaises(c.Stop):
                c.prepare_resume()
            last["error_code"] = None
            dest, totals = c.prepare_resume()
            self.assertEqual(dest.name,check.CONTINUATION)
            self.assertEqual(totals["skipped"],1)
            with self.assertRaises(FileExistsError):
                c.prepare_resume()

    def test_check_retry_folder(self):
        image = Mock()
        image.stat.return_value.st_size = 1
        with (memory_run() as root, patch.object(Path, "glob", autospec=True, return_value=[image]) as files,
              patch.object(Path, "read_text", side_effect=['{"pid":0,"start":"test","target":1}', '[]'])):
            c.append(root/"attempts.jsonl",seq=1,note_id="a")
            c.append(root/"retries.jsonl",seq=1,note_id="a",trial=1,wait_sec=65,failure="timeout")
            c.append(root/"results.jsonl",seq=1,note_id="a",trial=2,status="verified",id_match=True,
                     complete_album=True,images_corrupt=0,images_expected=1,images_verified=1,total_bytes=1,stop=None)
            self.assertEqual(check.check()["images"],1)
            files.assert_called_once_with(root/"images_try2"/"a","*.jpeg")


if __name__ == "__main__":
    unittest.main()
