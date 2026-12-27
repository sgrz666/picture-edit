import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import AsyncMock, Mock, patch

import collect as c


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
        self.assertEqual(c.outcome(row, {"page_http":302, "redirect":"404"}, dl), "page_error")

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
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out/"private").mkdir()
            (out/"private/existing.json").write_text("[]")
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
            records = list(map(json.loads,(out/"results.jsonl").read_text().splitlines()))
            self.assertEqual(len(records), 2 if block else 3)
            self.assertEqual(dl.download_one_note.await_count,len(records))
            self.assertTrue(all(60<=r["wait_sec"]<=70 for r in records[:-1]))
            self.assertEqual(records[-1]["wait_sec"],0)

    async def test_stop_before_next(self):
        await self.scenario(True)

    async def test_limit(self):
        await self.scenario(False)


if __name__ == "__main__":
    unittest.main()
