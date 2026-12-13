"""Local HTTP/OAuth integration checks; fake Google, synthetic videos, no models."""
import importlib.util
import io
import json
import os
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlencode, urlparse
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "pose_drive_http_checks", ROOT / "app/pose_comparison_v1/server.py")
app = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(app)

CLIENT = {"installed": {
    "client_id": "123-http-unit-test.apps.googleusercontent.com",
    "client_secret": "GOCSPX-private-http-test-only",
}}
CODE = "authorization-code-http-test-only"
ACCESS_TOKEN = "access-token-http-test-only"


class QuietHandler(app.Handler):
    def log_message(self, *_args):
        pass


class Response(io.BytesIO):
    def __init__(self, body, url, headers=None):
        super().__init__(body)
        self.url, self.headers = url, headers or {}

    def geturl(self):
        return self.url


class FakeGoogle:
    """Only the official token + one explicitly selected video are implemented."""
    def __init__(self):
        self.video = None
        self.requests = []

    def open(self, request, timeout):
        self.requests.append(request)
        if request.full_url == "https://oauth2.googleapis.com/token":
            form = parse_qs(request.data.decode("ascii"))
            if form.get("code") != [CODE] or not form.get("code_verifier"):
                raise AssertionError("Unexpected OAuth code or missing PKCE")
            body = json.dumps({"access_token": ACCESS_TOKEN, "token_type": "Bearer"}).encode()
            return Response(body, request.full_url)
        parsed = urlparse(request.full_url)
        if (parsed.scheme != "https" or parsed.netloc != "www.googleapis.com"
                or parsed.path != "/drive/v3/files/selected_video" or self.video is None):
            raise AssertionError("Unexpected network request")
        if request.get_header("Authorization") != "Bearer " + ACCESS_TOKEN:
            raise AssertionError("Missing access token")
        if parse_qs(parsed.query).get("alt") == ["media"]:
            return Response(self.video, request.full_url, {"Content-Length": str(len(self.video))})
        metadata = {"id": "selected_video", "name": "Drive bebeği.avi", "mimeType": "video/x-msvideo",
                    "size": str(len(self.video)), "capabilities": {"canDownload": True}}
        return Response(json.dumps(metadata).encode(), request.full_url)


class DriveHTTPChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.http = ThreadingHTTPServer(("127.0.0.1", 0), QuietHandler)
        cls.thread = threading.Thread(target=cls.http.serve_forever, daemon=True)
        cls.thread.start()
        cls.base = f"http://127.0.0.1:{cls.http.server_port}"
        cls.inference = patch.object(app.engine, "analyze_video",
                                    side_effect=AssertionError("Drive import must not run pose inference"))
        cls.inference_mock = cls.inference.start()

    @classmethod
    def tearDownClass(cls):
        cls.http.shutdown()
        cls.http.server_close()
        cls.thread.join()
        cls.inference_mock.assert_not_called()
        cls.inference.stop()

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="pose_drive_http_")
        # Keep coverage for the reusable service's legacy local-config mode.
        # The shipped server uses publisher mode, tested separately below.
        self.config_mode = patch.object(app, "DRIVE_APP_CONFIG", None)
        self.config_mode.start()
        app.DATA = Path(self.temp.name) / "data"
        app.VIDEOS.clear()
        app.MEDIA.clear()
        app.JOBS.clear()
        app.RESULTS.clear()
        self.google = FakeGoogle()
        self.service = app.drive_service()
        self.service.opener = self.google
        self.browser = patch.object(app.webbrowser, "open", return_value=True)
        self.browser_mock = self.browser.start()

    def tearDown(self):
        self.browser.stop()
        self.service.close()
        if self.service._worker:
            self.service._worker.join(timeout=5)
            self.assertFalse(self.service._worker.is_alive())
        app.DRIVE_SERVICES.pop(str(app.DATA.resolve()), None)
        self.temp.cleanup()
        self.config_mode.stop()

    def request(self, path, data=None, *, authorized=False, headers=None, raw=None):
        headers = dict(headers or {})
        if authorized:
            headers["X-Pose-Token"] = app.TOKEN
        payload = raw
        if data is not None:
            payload = json.dumps(data, ensure_ascii=False).encode("utf-8")
        if payload is not None:
            headers.setdefault("Content-Type", "application/json")
        try:
            response = urlopen(Request(self.base + path, data=payload, headers=headers), timeout=10)
        except HTTPError as exc:
            response = exc
        with response:
            return response.status, response.read(), response.headers

    def configure(self):
        status, body, _ = self.request("/api/drive/configure", {"credentials": CLIENT}, authorized=True)
        self.assertEqual(status, 200, body)
        return json.loads(body)

    def start(self):
        self.configure()
        status, body, _ = self.request("/api/drive/start", {}, authorized=True)
        self.assertEqual(status, 200, body)
        result = json.loads(body)
        return result, parse_qs(urlparse(result["authorization_url"]).query)

    def callback(self, **query):
        return self.request("/api/drive/callback?" + urlencode(query))

    def test_unconfigured_status_and_video_list_do_not_require_a_google_account(self):
        status, raw, _ = self.request("/api/drive/status")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(raw)["status"], "idle")
        self.assertFalse(json.loads(raw)["configured"])
        self.assertEqual(json.loads(self.request("/api/drive/videos")[1]), {"videos": []})
        self.assertEqual(self.google.requests, [])
        self.browser_mock.assert_not_called()

    def test_all_drive_mutations_require_local_token_host_and_origin(self):
        for route in ("/api/drive/configure", "/api/drive/start", "/api/drive/cancel"):
            with self.subTest(route=route):
                body = {"credentials": CLIENT}
                self.assertEqual(self.request(route, body)[0], 403)
                self.assertEqual(self.request(route, body, authorized=True,
                    headers={"Origin": "https://unrelated.example"})[0], 403)
                self.assertEqual(self.request(route, body, authorized=True,
                    headers={"Host": "unrelated.example"})[0], 403)
        for route in ("/api/drive/status", "/api/drive/videos", "/api/drive/callback?state=wrong"):
            self.assertEqual(self.request(route, headers={"Host": "unrelated.example"})[0], 403)
        self.assertFalse(self.service.status()["configured"])
        self.browser_mock.assert_not_called()

    def test_stale_tab_can_refresh_nonce_without_starting_duplicate_selection(self):
        self.configure()
        status, raw, _ = self.request('/api/drive/start', {'open_browser': False},
            headers={'Origin': self.base, 'X-Pose-Token': 'previous-server-session'})
        self.assertEqual(status, 403)
        self.assertEqual(json.loads(raw)['code'], 'SESSION_EXPIRED')
        self.assertEqual(self.service.status()['status'], 'idle')
        self.assertEqual(self.google.requests, [])
        self.browser_mock.assert_not_called()
        bootstrap_status, bootstrap_raw, _ = self.request('/api/bootstrap')
        self.assertEqual(bootstrap_status, 200)
        nonce = json.loads(bootstrap_raw)['token']
        status, raw, _ = self.request('/api/drive/start', {'open_browser': False},
            headers={'Origin': self.base, 'X-Pose-Token': nonce})
        self.assertEqual(status, 200)
        self.assertEqual(self.service.status()['status'], 'awaiting_authorization')
        self.browser_mock.assert_not_called()

    def test_cross_origin_stale_request_cannot_use_session_refresh_path(self):
        status, raw, _ = self.request('/api/drive/start', {'open_browser': False},
            headers={'Origin': 'https://unrelated.example', 'X-Pose-Token': 'previous-session'})
        self.assertEqual(status, 403)
        self.assertEqual(json.loads(raw)['code'], 'LOCAL_ORIGIN_REQUIRED')
        self.assertEqual(self.service.status()['status'], 'idle')
        self.browser_mock.assert_not_called()

    def test_invalid_configuration_and_json_do_not_modify_configuration(self):
        for value in ({}, {"credentials": {}}, {"credentials": {"web": CLIENT["installed"]}}, []):
            with self.subTest(value=value):
                self.assertEqual(self.request("/api/drive/configure", value, authorized=True)[0], 400)
        self.assertEqual(self.request("/api/drive/configure", authorized=True, raw=b"{broken")[0], 400)
        self.assertEqual(self.request("/api/drive/configure", authorized=True, raw=b"x" * 65537)[0], 400)
        self.assertFalse(self.service.config_path.exists())

    def test_saved_configuration_is_private_and_status_contains_no_credentials(self):
        result = self.configure()
        self.assertTrue(result["configured"])
        self.assertEqual(os.stat(self.service.config_path).st_mode & 0o777, 0o600)
        persisted = json.loads(self.service.config_path.read_text())
        self.assertEqual(persisted, CLIENT)
        _, raw, headers = self.request("/api/drive/status")
        self.assertNotIn(CLIENT["installed"]["client_id"].encode(), raw)
        self.assertNotIn(CLIENT["installed"]["client_secret"].encode(), raw)
        self.assertNotIn(str(self.temp.name).encode(), raw)
        self.assertEqual(headers["Cache-Control"], "no-store")
        reloaded = app.DrivePickerService(app.DATA, lambda video: None, app.engine.inspect_video, app.EXTENSIONS)
        self.assertTrue(reloaded.status()["configured"])
        reloaded.close()

    def test_start_uses_native_picker_multi_select_pkce_and_local_callback(self):
        result, query = self.start()
        self.assertTrue(result["browser_opened"])
        self.assertEqual(query["redirect_uri"], [self.base + "/api/drive/callback"])
        self.assertEqual(query["trigger_onepick"], ["true"])
        self.assertEqual(query["allow_multiple"], ["true"])
        self.assertEqual(query["code_challenge_method"], ["S256"])
        self.assertEqual(query["scope"], ["https://www.googleapis.com/auth/drive.file"])
        self.assertNotIn("client_secret", query)
        self.browser_mock.assert_called_once_with(result["authorization_url"], new=2)
        state = self.request("/api/drive/status")[1]
        self.assertNotIn(query["state"][0].encode(), state)
        self.assertNotIn(self.service._pending["verifier"].encode(), state)
        self.assertEqual(self.google.requests, [])

    def test_missing_configuration_does_not_open_browser(self):
        self.assertEqual(self.request("/api/drive/start", {}, authorized=True)[0], 400)
        self.browser_mock.assert_not_called()

    def test_popup_preparation_keeps_authorization_pending_without_opening_system_browser(self):
        self.configure()
        status, raw, _ = self.request('/api/drive/start', {'open_browser':False}, authorized=True)
        self.assertEqual(status, 200, raw)
        result = json.loads(raw)
        self.assertFalse(result['browser_opened'])
        self.assertFalse(result['open_browser'])
        self.assertTrue(result['authorization_url'].startswith('https://accounts.google.com/'))
        self.assertEqual(self.service.status()['status'], 'awaiting_authorization')
        self.browser_mock.assert_not_called()
        self.assertEqual(self.google.requests, [])

    def test_invalid_popup_mode_does_not_start_an_authorization(self):
        self.configure()
        for mode in ('false', 0, None, []):
            status, _, _ = self.request('/api/drive/start', {'open_browser':mode}, authorized=True)
            self.assertEqual(status, 400)
        self.assertEqual(self.service.status()['status'], 'idle')
        self.browser_mock.assert_not_called()

    def test_start_and_reconfigure_conflict_while_selection_is_pending(self):
        self.start()
        self.assertEqual(self.request("/api/drive/start", {}, authorized=True)[0], 409)
        self.assertEqual(self.request("/api/drive/configure", {"credentials": CLIENT}, authorized=True)[0], 409)
        self.assertEqual(self.browser_mock.call_count, 1)
        self.assertEqual(self.google.requests, [])

    def test_browser_open_failure_allows_retry_without_stale_authorization(self):
        self.configure()
        for failure in (False, OSError("no browser"), app.webbrowser.Error("browser unavailable")):
            with self.subTest(failure=type(failure).__name__):
                self.browser_mock.side_effect = failure if isinstance(failure, Exception) else None
                self.browser_mock.return_value = False
                status, raw, _ = self.request("/api/drive/start", {}, authorized=True)
                self.assertEqual(status, 200, raw)
                self.assertFalse(json.loads(raw)["browser_opened"])
                self.assertEqual(self.service.status()["status"], "cancelled")
                self.assertIsNone(self.service._pending)
        self.assertEqual(self.browser_mock.call_count, 3)

    def test_invalid_callback_has_safe_html_and_does_not_consume_pending_selection(self):
        _, query = self.start()
        status, raw, headers = self.callback(state="wrong-http-state", code=CODE,
                                             picked_file_ids="<script>alert(1)</script>")
        self.assertEqual(status, 400)
        self.assertIn("text/html", headers["Content-Type"])
        self.assertEqual(headers["Referrer-Policy"], "no-referrer")
        self.assertEqual(headers["Cache-Control"], "no-store")
        for secret in (CODE, "wrong-http-state", "<script>", query["state"][0]):
            self.assertNotIn(secret.encode(), raw)
        self.assertEqual(self.service.status()["status"], "awaiting_authorization")
        self.assertEqual(self.google.requests, [])

    def test_google_cancellation_is_reported_and_callback_cannot_be_replayed(self):
        _, query = self.start()
        status, raw, _ = self.callback(state=query["state"][0], error="access_denied")
        self.assertEqual(status, 200)
        self.assertIn("iptal", raw.decode().lower())
        self.assertEqual(self.service.status()["status"], "cancelled")
        self.assertNotIn(query["state"][0].encode(), raw)
        self.assertEqual(self.callback(state=query["state"][0], error="access_denied")[0], 400)
        self.assertEqual(self.google.requests, [])

    def test_local_cancel_invalidates_google_callback_and_preserves_existing_jobs(self):
        _, query = self.start()
        marker = {"id": "unrelated-comparison-job", "status": "running"}
        app.JOBS.append(marker)
        status, raw, _ = self.request("/api/drive/cancel", {}, authorized=True)
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(raw)["status"], "cancelled")
        self.assertEqual(app.JOBS, [marker])
        self.assertEqual(self.callback(state=query["state"][0], code=CODE,
                                       picked_file_ids="selected_video")[0], 400)
        self.assertEqual(self.google.requests, [])

    def test_completed_import_is_registered_streamable_and_restored_without_inference(self):
        import cv2
        import numpy as np

        original = Path(self.temp.name) / "synthetic.avi"
        writer = cv2.VideoWriter(str(original), cv2.VideoWriter_fourcc(*"MJPG"), 10., (96, 128))
        self.assertTrue(writer.isOpened(), "Synthetic test video encoder unavailable")
        try:
            for index in range(20):
                writer.write(np.full((128, 96, 3), index * 5, dtype=np.uint8))
        finally:
            writer.release()
        self.google.video = original.read_bytes()
        _, query = self.start()
        status, raw, _ = self.callback(state=query["state"][0], code=CODE,
                                      picked_file_ids="selected_video")
        self.assertEqual(status, 200, raw)
        self.assertNotIn(CODE.encode(), raw)
        self.service._worker.join(timeout=5)
        self.assertFalse(self.service._worker.is_alive())
        state = self.service.status()
        self.assertEqual((state["status"], state["completed_files"]), ("completed", 1), state)
        video_id = state["imported"][0]["video_id"]
        self.assertIn(video_id, app.VIDEOS)
        registered = app.VIDEOS[video_id]
        self.assertEqual(registered["duration_sec"], registered["duration"])
        self.assertEqual(registered["duration"], 2.)
        self.assertEqual(registered["thumbnail_url"], "/thumbnail/" + video_id)
        self.assertEqual(app.JOBS, [])
        sources = app.annotation_store().registered_videos()
        self.assertEqual(len(sources), 1)
        self.assertEqual(sources[0]["duration_sec"], 2.)
        self.assertEqual(app.annotation_store().list(video_id), [])
        app.VIDEOS.clear()
        app.restore_annotation_videos()
        self.assertIn(video_id, app.VIDEOS)
        route = "/api/annotations?" + urlencode({"video_id": video_id})
        status, raw, _ = self.request(route)
        self.assertEqual(status, 200, raw)
        details = json.loads(raw)
        self.assertEqual(details["video"]["duration_sec"], 2.)
        self.assertEqual(details["annotations"], [])
        status, raw, headers = self.request(details["video"]["media_url"], headers={"Range": "bytes=0-15"})
        self.assertEqual((status, raw), (206, self.google.video[:16]))
        self.assertEqual(headers["Accept-Ranges"], "bytes")
        all_public = json.dumps(state) + self.request("/api/drive/status")[1].decode()
        self.assertNotIn(CODE, all_public)
        self.assertNotIn(ACCESS_TOKEN, all_public)
        self.assertNotIn(CLIENT["installed"]["client_secret"], all_public)
        for path in app.DATA.rglob("*"):
            if path.is_file():
                contents = path.read_bytes()
                self.assertNotIn(CODE.encode(), contents, path)
                self.assertNotIn(ACCESS_TOKEN.encode(), contents, path)

    def test_frontend_module_is_served_but_credentials_and_backend_are_private(self):
        self.configure()
        status, raw, headers = self.request("/google_drive_ui_v1.js")
        self.assertEqual(status, 200)
        self.assertEqual(raw, (app.APP / "google_drive_ui_v1.js").read_bytes())
        self.assertIn("javascript", headers["Content-Type"])
        for route in ("/google_drive_picker_v1.py", "/google_drive/client.json",
                      "/outputs/library_comparison_app/google_drive/client.json"):
            self.assertEqual(self.request(route)[0], 404)


class PublisherDriveHTTPChecks(unittest.TestCase):
    request = DriveHTTPChecks.request

    @classmethod
    def setUpClass(cls):
        cls.http = ThreadingHTTPServer(("127.0.0.1", 0), QuietHandler)
        cls.thread = threading.Thread(target=cls.http.serve_forever, daemon=True)
        cls.thread.start()
        cls.base = f"http://127.0.0.1:{cls.http.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.http.shutdown()
        cls.http.server_close()
        cls.thread.join()

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="pose_publisher_http_")
        app.DATA = Path(self.temp.name) / "data"
        self.application_config = Path(self.temp.name) / "app/google_drive_app.json"
        self.mode = patch.object(app, "DRIVE_APP_CONFIG", self.application_config)
        self.mode.start()
        app.VIDEOS.clear()
        app.JOBS.clear()
        self.browser = patch.object(app.webbrowser, "open", return_value=True)
        self.browser_mock = self.browser.start()

    def tearDown(self):
        service = app.DRIVE_SERVICES.pop(str(app.DATA.resolve()), None)
        if service:
            service.close()
        self.browser.stop()
        self.mode.stop()
        self.temp.cleanup()

    def write_publisher(self, data=CLIENT):
        self.application_config.parent.mkdir(parents=True, exist_ok=True)
        self.application_config.write_text(json.dumps(data))

    def test_missing_publisher_config_never_requires_user_setup_or_opens_auth(self):
        status, raw, _ = self.request('/api/drive/status')
        self.assertEqual(status, 200)
        data = json.loads(raw)
        self.assertFalse(data['configured'])
        self.assertEqual(data['configuration_source'], 'missing')
        self.assertIn('yayıncı', data['message'])
        self.assertEqual(self.request('/api/drive/start', {}, authorized=True)[0], 400)
        self.assertEqual(self.request('/api/drive/configure', {'credentials': CLIENT}, authorized=True)[0], 409)
        self.browser_mock.assert_not_called()
        self.assertFalse((app.DATA/'google_drive/client.json').exists())

    def test_shipped_identity_starts_picker_without_any_user_json_upload(self):
        self.write_publisher()
        status, raw, _ = self.request('/api/drive/status')
        data = json.loads(raw)
        self.assertTrue(data['configured'])
        self.assertEqual(data['configuration_source'], 'publisher')
        self.assertNotIn(CLIENT['installed']['client_id'].encode(), raw)
        self.assertNotIn(CLIENT['installed']['client_secret'].encode(), raw)
        status, raw, _ = self.request('/api/drive/start', {'open_browser': False}, authorized=True)
        self.assertEqual(status, 200, raw)
        query = parse_qs(urlparse(json.loads(raw)['authorization_url']).query)
        self.assertEqual(query['client_id'], [CLIENT['installed']['client_id']])
        self.assertEqual(query['scope'], ['https://www.googleapis.com/auth/drive.file'])
        self.assertEqual(query['trigger_onepick'], ['true'])
        self.assertEqual(query['code_challenge_method'], ['S256'])
        self.assertFalse((app.DATA/'google_drive/client.json').exists())
        self.browser_mock.assert_not_called()

    def test_corrupt_publisher_config_does_not_fall_back_to_a_local_identity(self):
        self.write_publisher({'web': CLIENT['installed']})
        local = app.DATA/'google_drive/client.json'
        local.parent.mkdir(parents=True)
        local.write_text(json.dumps(CLIENT))
        status, raw, _ = self.request('/api/drive/status')
        self.assertEqual(status, 200)
        data = json.loads(raw)
        self.assertFalse(data['configured'])
        self.assertEqual(data['configuration_source'], 'invalid_publisher')
        self.assertEqual(self.request('/api/drive/start', {}, authorized=True)[0], 400)
        self.browser_mock.assert_not_called()

    def test_publisher_config_file_is_not_a_static_download(self):
        self.write_publisher()
        self.assertEqual(self.request('/google_drive_app.json')[0], 404)
        self.assertEqual(self.request('/app/pose_comparison_v1/google_drive_app.json')[0], 404)


if __name__ == "__main__":
    unittest.main()
