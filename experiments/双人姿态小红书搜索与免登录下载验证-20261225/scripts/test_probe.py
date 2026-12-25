"""离线回归，不访问小红书。"""
import io
import json
import unittest
from unittest.mock import AsyncMock, Mock

import probe


NOTE = "abcdef0123456789abcdef01"
BASE = f"https://www.xiaohongshu.com/search_result/{NOTE}"
URL = BASE + "?xsec_token=sample%2Bvalue%3D&xsec_source=pc_search"


class Links(unittest.TestCase):
    def test_preserve_query(self):
        normalized = URL.replace("/search_result/", "/explore/")
        self.assertEqual(probe.note_link(URL), (NOTE, "search_result", normalized))
        self.assertEqual(probe.note_link(normalized), (NOTE, "explore", normalized))

    def test_reject(self):
        for url in (None, BASE, BASE + "?xsec_token=", URL + "&xsec_token=other",
                    URL.replace("www.", "spoof."), URL.replace("https:", "http:"),
                    URL + "\n" + URL, URL + "&next=https://xhslink.com/abc",
                    URL.replace("search_result", "user/profile")):
            with self.subTest(url=url):
                self.assertIsNone(probe.note_link(url))

    def test_queue(self):
        urls = [URL, URL.replace("sample", "later"), BASE]
        self.assertEqual(probe.queue_notes(urls, set()), (2, {NOTE: URL}))
        self.assertEqual(probe.queue_notes(urls, {NOTE}), (2, {}))

    def test_stdin(self):
        for raw in (URL + "\n", json.dumps([{"url": URL, "author_url": "ignored"}])):
            self.assertEqual(probe.reviewed_urls(io.StringIO(raw), 1), [URL])
        for raw in (URL + "\n" + BASE, URL + "\n" + URL):
            with self.assertRaises(RuntimeError):
                probe.reviewed_urls(io.StringIO(raw), 1)


class Download(unittest.IsolatedAsyncioTestCase):
    async def test_video_and_raw_rejection(self):
        xhs = Mock(extract_links=AsyncMock(return_value=[]))
        raw, detail = Mock(), Mock()
        raw.json.return_value = {"message": "提取小红书作品链接失败"}
        detail.json.return_value = {"data": {"作品ID": NOTE, "作品类型": "视频", "下载地址": ["unused"]}}
        api = Mock(post=AsyncMock(side_effect=[raw, detail]))
        row = await probe.download_note(api, xhs, URL, None)
        self.assertEqual(row["status"], "video_skipped")
        self.assertTrue(row["raw_rejected"])
        self.assertNotIn("sample", json.dumps(row))
        payload = api.post.await_args.kwargs["json"]
        self.assertEqual(payload["index"], [1])
        self.assertNotIn("cookie", payload)
        self.assertEqual(payload["url"], probe.note_link(URL)[2])

    async def test_stop_on_cookie(self):
        client = Mock(cookies={}, headers={"Cookie": "example"}, request=AsyncMock())
        probe.watch_client(client, {}, "page")
        with self.assertRaisesRegex(RuntimeError, "unexpected_cookie"):
            await client.request("GET", URL)
        self.assertTrue(client.verify and client.discard_cookies)
        self.assertFalse(client.allow_redirects)

    async def test_no_detail_and_wrong_id(self):
        for data, status in [(None, "no_detail"), ({"作品ID": "other"}, "id_mismatch")]:
            xhs = Mock(extract_links=AsyncMock(return_value=[URL]))
            reply = Mock()
            reply.json.return_value = {"data": data}
            api = Mock(post=AsyncMock(return_value=reply))
            row = await probe.download_note(api, xhs, URL, None)
            self.assertEqual(row["status"], status)


if __name__ == "__main__":
    unittest.main()
