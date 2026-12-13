"""Local upload integration checks: synthetic videos/ZIPs, isolated storage, no models."""
import importlib
import importlib.util
import io
import json
import stat
import tempfile
import threading
import unittest
import zipfile
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "pose_video_upload_http_checks", ROOT / "app/pose_comparison_v1/server.py")
app = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(app)


class QuietHandler(app.Handler):
    def log_message(self, *_args):
        pass


class VideoUploadHTTPChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import cv2
        import numpy as np

        cls.fixtures = tempfile.TemporaryDirectory(prefix="pose_upload_fixtures_")
        cls.fixture_dir = Path(cls.fixtures.name)
        for name, codec in (("sample.avi", "MJPG"), ("sample.mp4", "mp4v")):
            path = cls.fixture_dir / name
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), 10., (96, 128))
            if not writer.isOpened():
                raise RuntimeError("Synthetic test video encoder unavailable: " + codec)
            try:
                for index in range(12):
                    writer.write(np.full((128, 96, 3), index * 12, dtype=np.uint8))
            finally:
                writer.release()
        cls.avi = (cls.fixture_dir / "sample.avi").read_bytes()
        cls.mp4 = (cls.fixture_dir / "sample.mp4").read_bytes()
        cls.http = ThreadingHTTPServer(("127.0.0.1", 0), QuietHandler)
        cls.thread = threading.Thread(target=cls.http.serve_forever, daemon=True)
        cls.thread.start()
        cls.base = f"http://127.0.0.1:{cls.http.server_port}"
        cls.inference = patch.object(app.engine, "analyze_video",
            side_effect=AssertionError("Importing videos must not run pose inference"))
        cls.inference_mock = cls.inference.start()

    @classmethod
    def tearDownClass(cls):
        cls.http.shutdown()
        cls.http.server_close()
        cls.thread.join()
        cls.inference_mock.assert_not_called()
        cls.inference.stop()
        cls.fixtures.cleanup()

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="pose_upload_http_")
        self.addCleanup(self.temp.cleanup)
        app.DATA = Path(self.temp.name) / "data"
        app.VIDEOS.clear()
        app.MEDIA.clear()
        app.JOBS.clear()
        app.RESULTS.clear()
        app.CANCEL.clear()
        app.WAKE.clear()
        app.SHUTDOWN.clear()
        # A pre-existing item must remain in the list after every import/failure.
        self.existing = app.engine.inspect_video(self.fixture_dir / "sample.avi")
        app.VIDEOS[self.existing["video_id"]] = dict(self.existing)
        self.original = json.loads(json.dumps(self.existing))

    def request(self, path, data=None, *, headers=None, authorized=False):
        headers = dict(headers or {})
        if authorized:
            headers["X-Pose-Token"] = app.TOKEN
        try:
            response = urlopen(Request(self.base + path, data=data, headers=headers), timeout=15)
        except HTTPError as error:
            response = error
        with response:
            return response.status, response.read(), response.headers

    def upload(self, body, name="videos.zip", *, authorized=True, headers=None):
        values = {"X-File-Name": quote(name), "Content-Type": "application/octet-stream"}
        values.update(headers or {})
        status, raw, response_headers = self.request("/api/upload", body,
            authorized=authorized, headers=values)
        return status, json.loads(raw), response_headers

    @staticmethod
    def archive(entries):
        output = io.BytesIO()
        with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for name, body in entries:
                archive.writestr(name, body)
        return output.getvalue()

    def assert_original_preserved(self):
        self.assertEqual(app.VIDEOS[self.original["video_id"]], self.original)
        self.assertEqual(app.JOBS, [])
        self.inference_mock.assert_not_called()

    def test_plain_avi_and_mp4_enter_existing_video_list_without_running_models(self):
        added = []
        for name, body in (("Bebek ş.avi", self.avi), ("other.mp4", self.mp4)):
            with self.subTest(name=name):
                status, result, _ = self.upload(body, name)
                self.assertEqual(status, 200, result)
                self.assertEqual(result["errors"], [])
                self.assertEqual(len(result["added_video_ids"]), 1)
                identity = result["added_video_ids"][0]
                added.append(identity)
                video = next(row for row in result["videos"] if row["video_id"] == identity)
                self.assertEqual(Path(video["path"]).read_bytes(), body)
                self.assertEqual(video["name"], name)
                self.assertGreater(video["duration"], 0)
                self.assertEqual(video["duration_sec"], video["duration"])
        self.assertEqual(set(app.VIDEOS), {self.original["video_id"], *added})
        self.assert_original_preserved()

    def test_nested_zip_imports_all_videos_ignores_nonvideo_and_preserves_old_item(self):
        payload = self.archive([
            ("first/bebek_ş.avi", self.avi),
            ("second/other.mp4", self.mp4),
            ("notes.txt", b"This is not a video."),
            ("__MACOSX/._sample.avi", b"Apple metadata"),
        ])
        status, result, _ = self.upload(payload)
        self.assertEqual(status, 200, result)
        self.assertEqual(len(result["added_video_ids"]), 2)
        self.assertEqual(result["errors"], [])
        self.assertEqual(len(result["videos"]), 3)
        added = [app.VIDEOS[identity] for identity in result["added_video_ids"]]
        self.assertEqual({Path(row["path"]).read_bytes() for row in added}, {self.avi, self.mp4})
        self.assertTrue(all(Path(row["path"]).resolve().is_relative_to(app.DATA.resolve()) for row in added))
        self.assertFalse(list(app.DATA.rglob("notes.txt")))
        self.assertFalse(list(app.DATA.rglob("*.zip")))
        self.assert_original_preserved()

    def test_partial_zip_keeps_valid_video_and_explains_bad_video(self):
        payload = self.archive([("valid.avi", self.avi), ("broken.mp4", b"not a decodable video")])
        status, result, _ = self.upload(payload)
        self.assertEqual(status, 200, result)
        self.assertEqual(len(result["added_video_ids"]), 1)
        self.assertTrue(result["errors"])
        self.assertEqual(len(app.VIDEOS), 2)
        self.assertEqual(Path(app.VIDEOS[result["added_video_ids"][0]]["path"]).read_bytes(), self.avi)
        self.assert_original_preserved()

    def test_bad_empty_or_videoless_inputs_do_not_publish_any_video(self):
        cases = [
            (b"", "empty.zip"),
            (b"not a zip", "broken.zip"),
            (self.archive([("readme.txt", b"no videos")]), "text-only.zip"),
            (self.archive([("valid.avi", self.avi)])[:-20], "truncated.zip"),
            (b"not a video", "broken.avi"),
            (b"plain text", "notes.txt"),
        ]
        for body, name in cases:
            with self.subTest(name=name):
                status, result, _ = self.upload(body, name)
                self.assertEqual(status, 400, result)
                self.assertTrue(result.get("error"))
                self.assertEqual(set(app.VIDEOS), {self.original["video_id"]})
        self.assert_original_preserved()

    def test_unsafe_zip_paths_and_symlink_are_rejected_before_video_publication(self):
        link = zipfile.ZipInfo("link.avi")
        link.create_system = 3
        link.external_attr = (stat.S_IFLNK | 0o777) << 16
        for entry in ("../escape.avi", "/absolute.avi", "C:/escape.avi", "nested\\escape.avi", link):
            with self.subTest(entry=str(entry)):
                unsafe_body = b"../outside" if isinstance(entry, zipfile.ZipInfo) else self.avi
                payload = self.archive([("valid.avi", self.avi), (entry, unsafe_body)])
                status, result, _ = self.upload(payload)
                self.assertEqual(status, 400, result)
                self.assertEqual(set(app.VIDEOS), {self.original["video_id"]})
                self.assertFalse((Path(self.temp.name) / "escape.avi").exists())
        self.assert_original_preserved()

    def test_upload_requires_token_and_trusted_host_origin(self):
        for headers, authorized in (({}, False), ({"X-Pose-Token": "wrong"}, False),
                                    ({"Origin": "https://unrelated.example"}, True),
                                    ({"Host": "unrelated.example"}, True)):
            with self.subTest(headers=headers):
                status, result, _ = self.upload(self.avi, "test.avi", authorized=authorized, headers=headers)
                self.assertEqual(status, 403, result)
        self.assertFalse((app.DATA / "uploads").exists())
        self.assert_original_preserved()

    def test_compressed_upload_and_expanded_archive_limits_leave_no_imported_video(self):
        with patch.object(app, "MAX_UPLOAD_BYTES", len(self.avi) - 1):
            status, result, _ = self.upload(self.avi, "too-large.avi")
            self.assertEqual(status, 400, result)
        imports = importlib.import_module("video_import_v1")
        payload = self.archive([("first.avi", self.avi), ("second.avi", self.avi)])
        with patch.object(imports, "MAX_TOTAL_BYTES", len(self.avi)):
            status, result, _ = self.upload(payload)
            self.assertEqual(status, 400, result)
        self.assertEqual(set(app.VIDEOS), {self.original["video_id"]})
        self.assert_original_preserved()

    def test_imported_videos_survive_registry_reload_without_annotation_or_analysis(self):
        status, result, _ = self.upload(self.archive([("nested/one.avi", self.avi), ("two.mp4", self.mp4)]))
        self.assertEqual(status, 200, result)
        identities = set(result["added_video_ids"])
        self.assertEqual(len(identities), 2)
        store = app.annotation_store()
        for identity in identities:
            self.assertEqual(store.list(identity), [])
        app.VIDEOS.clear()
        app.restore_annotation_videos()
        self.assertTrue(identities.issubset(app.VIDEOS))
        for identity in identities:
            route = "/api/annotations/video?" + urlencode({"video_id": identity})
            status, raw, headers = self.request(route, headers={"Range": "bytes=11-42"})
            self.assertEqual(status, 206)
            self.assertEqual(raw, Path(app.VIDEOS[identity]["path"]).read_bytes()[11:43])
            self.assertEqual(len(raw), 32)
        self.assertEqual(app.JOBS, [])
        self.inference_mock.assert_not_called()

    def test_failed_input_cleanup_does_not_remove_source_or_previous_uploads(self):
        source = self.fixture_dir / "sample.avi"
        before = source.read_bytes()
        status, result, _ = self.upload(self.avi, "good.avi")
        self.assertEqual(status, 200, result)
        saved = Path(app.VIDEOS[result["added_video_ids"][0]]["path"])
        status, error, _ = self.upload(b"not a zip", "bad.zip")
        self.assertEqual(status, 400, error)
        self.assertEqual(saved.read_bytes(), before)
        self.assertEqual(source.read_bytes(), before)
        self.assert_original_preserved()


if __name__ == "__main__":
    unittest.main(verbosity=2)
