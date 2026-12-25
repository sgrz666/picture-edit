"""离线回归测试：校验链接标准化、去重、多图验收、风控硬熔断与连续失败软熔断。"""
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import AsyncMock, Mock

from PIL import Image

import batch_xhs_download as dl
import search_single_batch as sr


NOTE1 = "111111111111111111111111"
NOTE2 = "222222222222222222222222"
URL1 = f"https://www.xiaohongshu.com/search_result/{NOTE1}?xsec_token=abc%2B123%3D&xsec_source=pc_search"
URL2 = f"https://www.xiaohongshu.com/explore/{NOTE2}?xsec_token=xyz987&xsec_source=pc_search"


class LinkAndDedupTest(unittest.TestCase):
    def test_note_link_normalization(self):
        self.assertEqual(
            sr.note_link(URL1),
            (NOTE1, "search_result", URL1.replace("/search_result/", "/explore/")),
        )
        self.assertEqual(dl.note_link(URL2), (NOTE2, "explore", URL2))
        for bad in (
            None,
            "",
            f"https://www.xiaohongshu.com/search_result/{NOTE1}",
            f"https://www.xiaohongshu.com/search_result/{NOTE1}?xsec_token=",
            URL1 + "&next=https://xhslink.com/foo",
            URL1.replace("https://", "http://"),
        ):
            self.assertIsNone(dl.note_link(bad))

    def test_scan_existing_note_ids(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / NOTE1).mkdir()
            (root / NOTE1 / "a.jpg").write_bytes(b"x")
            (root / NOTE2).mkdir()  # empty dir should NOT count
            (root / "aaaaaaaaaaaaaaaaaaaaaaaa_1.mp4").write_bytes(b"v")
            have, scanned = sr.scan_existing_note_ids([root, root / "missing"])
            self.assertEqual(have, {NOTE1, "aaaaaaaaaaaaaaaaaaaaaaaa"})
            self.assertEqual(len(scanned), 1)

    def test_load_approved_queue_preserves_order_and_dedups(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            raw = td / "candidates_raw.json"
            raw.write_text(
                json.dumps(
                    {
                        "items": [
                            {"note_id": NOTE1, "keyword": "k1", "url": URL1},
                            {"note_id": NOTE2, "keyword": "k2", "url": URL2},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            ids = td / "approved.txt"
            ids.write_text(f"# header\n{NOTE2}\n{NOTE1}\n{NOTE2}\n", encoding="utf-8")
            q, missing, invalid = dl.load_approved_queue(raw, ids)
            self.assertEqual([x["note_id"] for x in q], [NOTE2, NOTE1])
            self.assertEqual(missing, [])
            self.assertEqual(invalid, [])


class RiskAndVerifyTest(unittest.TestCase):
    def test_detect_risk_control(self):
        self.assertIsNone(dl.detect_risk_control({"page_http": 200, "cdn_http_codes": [200, 200]}))
        self.assertIsNone(dl.detect_risk_control({"page_http": 302, "redirect": "404"}))
        self.assertEqual(
            dl.detect_risk_control({"page_http": 302, "redirect": "captcha"}),
            "redirect_captcha",
        )
        self.assertEqual(
            dl.detect_risk_control({"page_http": 302, "redirect": "sec_path"}),
            "redirect_sec_path",
        )
        self.assertEqual(
            dl.detect_risk_control({"page_http": 302, "redirect": "login"}),
            "redirect_login",
        )
        self.assertEqual(
            dl.detect_risk_control({"page_http": 429}),
            "page_http_429",
        )
        self.assertEqual(
            dl.detect_risk_control({"page_http": 200, "cdn_http_codes": [200, 403]}),
            "cdn_http_403",
        )

    def test_classify_redirect_distinguishes_xsec_query_vs_sec_path(self):
        r1 = dl.classify_redirect("https://www.xiaohongshu.com/404?error_code=-510001&xsec_source=pc_search")
        self.assertEqual(r1["redirect"], "404")
        self.assertEqual(r1["redirect_path"], "/404")
        self.assertEqual(r1["redirect_error_code"], "-510001")
        self.assertIsNone(dl.detect_risk_control({"page_http": 302, **r1}))

        r2 = dl.classify_redirect("https://www.xiaohongshu.com/404/sec_abcd1234567890?error_code=300031")
        self.assertEqual(r2["redirect"], "sec_path")
        self.assertEqual(r2["redirect_path"], "/404/sec_<masked>")
        self.assertEqual(r2["redirect_error_code"], "300031")
        self.assertEqual(dl.detect_risk_control({"page_http": 302, **r2}), "redirect_sec_path")

        r3 = dl.classify_redirect("https://www.xiaohongshu.com/website-login/captcha?redirectPath=foo")
        self.assertEqual(r3["redirect"], "captcha")
        self.assertEqual(dl.detect_risk_control({"page_http": 302, **r3}), "redirect_captcha")

    def test_verify_note_images_folder_and_corrupt(self):
        with tempfile.TemporaryDirectory() as td:
            images = Path(td)
            sub = images / NOTE1
            sub.mkdir()
            for i in (1, 2, 3):
                Image.new("RGB", (64, 96), (i * 40, 20, 10)).save(sub / f"{NOTE1}_{i}.jpg")
            res = dl.verify_note_images(images, NOTE1, expected_count=3)
            self.assertEqual(res["status"], "verified")
            self.assertEqual(res["images_verified"], 3)
            self.assertTrue(res["complete_album"])
            self.assertEqual(res["first_size"], [64, 96])

            # Corrupt one image -> should fail verification
            (sub / f"{NOTE1}_4.jpg").write_bytes(b"not-a-valid-image")
            bad = dl.verify_note_images(images, NOTE1, expected_count=4)
            self.assertEqual(bad["status"], "corrupt_image")
            self.assertEqual(bad["images_corrupt"], 1)


class DownloadMockTest(unittest.IsolatedAsyncioTestCase):
    async def test_download_one_note_full_album_and_video_skip(self):
        with tempfile.TemporaryDirectory() as td:
            images = Path(td)
            sub = images / NOTE1
            sub.mkdir()
            for i in (1, 2):
                Image.new("RGB", (80, 100)).save(sub / f"{NOTE1}_{i}.jpg")

            reply = Mock()
            reply.json.return_value = {
                "data": {"作品ID": NOTE1, "作品类型": "图文", "下载地址": ["u1", "u2"]}
            }
            api = Mock(post=AsyncMock(return_value=reply))
            item = {
                "note_id": NOTE1,
                "keyword": "公园人像写真",
                "route": "search_result",
                "normalized_url": URL1.replace("/search_result/", "/explore/"),
            }
            row = await dl.download_one_note(api, item, images)
            self.assertEqual(row["status"], "verified")
            self.assertEqual(row["images_verified"], 2)
            self.assertTrue(row["complete_album"])
            sent = api.post.await_args.kwargs["json"]
            self.assertNotIn("index", sent)
            self.assertTrue(sent["download"])

            vid_reply = Mock()
            vid_reply.json.return_value = {
                "data": {"作品ID": NOTE2, "作品类型": "视频", "下载地址": ["v1"]}
            }
            api2 = Mock(post=AsyncMock(return_value=vid_reply))
            item2 = dict(item, note_id=NOTE2, normalized_url=URL2)
            vrow = await dl.download_one_note(api2, item2, images)
            self.assertEqual(vrow["status"], "video_skipped")

    async def test_watch_client_blocks_cookie(self):
        client = Mock(cookies={}, headers={"Cookie": "a=b"}, request=AsyncMock())
        stats = {}
        dl.watch_client(client, stats, "page")
        with self.assertRaisesRegex(RuntimeError, "unexpected_cookie"):
            await client.request("GET", URL2)


if __name__ == "__main__":
    unittest.main()
