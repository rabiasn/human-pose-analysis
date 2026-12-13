"""HTTP checks for human video annotations; uses tiny synthetic videos, no models."""
import csv
import importlib.util
import io
import json
import os
import sqlite3
import tempfile
import threading
import unittest
from contextlib import closing
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "pose_annotation_http_checks", ROOT / "app/pose_comparison_v1/server.py")
app = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(app)


class QuietHandler(app.Handler):
    def log_message(self, *_args):
        pass


class AnnotationHTTPChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.http = ThreadingHTTPServer(("127.0.0.1", 0), QuietHandler)
        cls.thread = threading.Thread(target=cls.http.serve_forever, daemon=True)
        cls.thread.start()
        cls.base = f"http://127.0.0.1:{cls.http.server_port}"
        cls.inference = patch.object(app.engine, "analyze_video",
                                    side_effect=AssertionError("Annotation must not run pose inference"))
        cls.inference_mock = cls.inference.start()

    @classmethod
    def tearDownClass(cls):
        cls.http.shutdown()
        cls.http.server_close()
        cls.thread.join()
        cls.inference_mock.assert_not_called()
        cls.inference.stop()

    def setUp(self):
        import cv2
        import numpy as np

        self.temp = tempfile.TemporaryDirectory(prefix="pose_annotation_http_")
        self.addCleanup(self.temp.cleanup)
        app.DATA = Path(self.temp.name) / "data"
        folder = Path(self.temp.name) / "input"
        folder.mkdir()
        for name, offset in (("bebek_ş.mp4.avi", 0), ("other.avi", 30)):
            writer = cv2.VideoWriter(str(folder / name),
                                     cv2.VideoWriter_fourcc(*"MJPG"), 10., (96, 128))
            if not writer.isOpened():
                raise RuntimeError("Synthetic test video encoder unavailable")
            try:
                for index in range(20):
                    writer.write(np.full((128, 96, 3), index * 5 + offset, dtype=np.uint8))
            finally:
                writer.release()
        app.VIDEOS.clear()
        app.MEDIA.clear()
        app.JOBS.clear()
        app.RESULTS.clear()
        app.CANCEL.clear()
        app.WAKE.clear()
        app.SHUTDOWN.clear()
        app.scan(folder)
        self.videos = sorted(app.VIDEOS.values(), key=lambda item: item["name"])
        self.video, self.other = self.videos
        self.video_id = self.video["video_id"]
        self.payload = dict(video_id=self.video_id, start_sec=0.25, end_sec=1.25,
                            label="Başını sağa çevirme", notes="Gövde sırtüstü.")

    def request(self, path, data=None, headers=None, *, authorized=False):
        headers = dict(headers or {})
        if authorized:
            headers["X-Pose-Token"] = app.TOKEN
        payload = None
        if data is not None:
            payload = json.dumps(data, ensure_ascii=False).encode("utf-8")
            headers.setdefault("Content-Type", "application/json")
        try:
            response = urlopen(Request(self.base + path, data=payload, headers=headers), timeout=10)
        except HTTPError as exc:
            response = exc
        with response:
            return response.status, response.read(), response.headers

    def query(self, route="/api/annotations", video_id=None):
        return route + "?" + urlencode({"video_id": video_id or self.video_id})

    def test_storage_failure_returns_error_without_breaking_comparison_startup(self):
        with patch.object(app, 'annotation_store', side_effect=sqlite3.OperationalError('locked')):
            status, raw, _ = self.request(self.query())
            self.assertEqual(status, 503)
            self.assertIn('error', json.loads(raw))
            status, _, _ = self.request('/api/annotations', self.payload, authorized=True)
            self.assertEqual(status, 503)
            with patch('builtins.print'):
                app.restore_annotation_videos()
        self.assertEqual(app.annotation_store().list(self.video_id), [])

    def create(self, **changes):
        status, body, _ = self.request("/api/annotations", {**self.payload, **changes}, authorized=True)
        self.assertEqual(status, 200, body)
        return json.loads(body)["annotation"]

    def test_list_returns_real_duration_and_private_original_source(self):
        status, raw, _ = self.request(self.query())
        self.assertEqual(status, 200, raw)
        result = json.loads(raw)
        self.assertEqual(result["annotations"], [])
        self.assertEqual(result["storage"], "local")
        self.assertEqual(result["video"]["duration_sec"], 2.)
        self.assertEqual(result["video"]["video_id"], self.video_id)
        self.assertTrue(result["video"]["media_url"].startswith("/api/annotations/video?video_id="))
        self.assertNotIn("path", result["video"])
        self.assertNotIn(str(Path(self.temp.name)), raw.decode())
        self.assertEqual(app.JOBS, [])

    def test_browser_annotation_module_is_served_but_database_code_is_private(self):
        status, body, headers = self.request("/annotations.js")
        self.assertEqual(status, 200, body)
        self.assertEqual(body, (app.APP / "annotations.js").read_bytes())
        self.assertIn("javascript", headers["Content-Type"])
        self.assertEqual(self.request("/annotation_store_v1.py")[0], 404)
        self.assertEqual(self.request(self.query(video_id="../../annotations.sqlite3"))[0], 404)

    def test_original_video_stream_supports_ranges_without_attachment(self):
        route = self.query("/api/annotations/video")
        expected = Path(self.video["path"]).read_bytes()
        status, body, headers = self.request(route, headers={"Range": "bytes=11-42"})
        self.assertEqual((status, body), (206, expected[11:43]))
        self.assertEqual(headers["Content-Range"], f"bytes 11-42/{len(expected)}")
        self.assertEqual(headers["Accept-Ranges"], "bytes")
        self.assertIsNone(headers["Content-Disposition"])
        self.assertEqual(self.request(route, headers={"Range": f"bytes={len(expected)}-"})[0], 416)

    def test_annotation_mutations_require_local_token_and_origin(self):
        for route in ("/api/annotations", "/api/annotations/update", "/api/annotations/delete"):
            with self.subTest(route=route):
                self.assertEqual(self.request(route, self.payload)[0], 403)
                self.assertEqual(self.request(route, self.payload,
                    headers={"Origin": "https://unrelated.example"}, authorized=True)[0], 403)
                self.assertEqual(self.request(route, self.payload,
                    headers={"Host": "unrelated.example"}, authorized=True)[0], 403)
        self.assertEqual(self.request(self.query(), headers={"Host": "unrelated.example"})[0], 403)

    def test_create_update_conflict_delete_and_soft_preservation(self):
        first = self.create(source="model")
        self.assertEqual(first["source"], "human")
        payload = {**self.payload, "id": first["id"], "revision": first["revision"],
                   "start_sec": 0.5, "label": "Başını sola çevirme"}
        status, body, _ = self.request("/api/annotations/update", payload, authorized=True)
        self.assertEqual(status, 200, body)
        updated = json.loads(body)["annotation"]
        self.assertEqual(updated["revision"], first["revision"] + 1)
        self.assertEqual(updated["start_sec"], 0.5)
        self.assertEqual(updated["created_at"], first["created_at"])
        self.assertEqual(self.request("/api/annotations/update", payload, authorized=True)[0], 409)
        deletion = dict(video_id=self.video_id, id=first["id"], revision=updated["revision"])
        status, body, _ = self.request("/api/annotations/delete", deletion, authorized=True)
        self.assertEqual(status, 200, body)
        self.assertIsNotNone(json.loads(body)["annotation"]["deleted_at"])
        self.assertEqual(json.loads(self.request(self.query())[1])["annotations"], [])
        import sqlite3
        with closing(sqlite3.connect(app.DATA / "annotations.sqlite3")) as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM annotations WHERE deleted_at IS NOT NULL").fetchone()[0], 1)
        self.assertEqual(self.request("/api/annotations/delete", deletion, authorized=True)[0], 404)

    def test_record_belongs_to_its_video_only(self):
        row = self.create()
        wrong = {**self.payload, "video_id": self.other["video_id"],
                 "id": row["id"], "revision": row["revision"]}
        for route in ("/api/annotations/update", "/api/annotations/delete"):
            with self.subTest(route=route):
                self.assertEqual(self.request(route, wrong, authorized=True)[0], 404)
        self.assertEqual(json.loads(self.request(self.query(video_id=self.other["video_id"]))[1])["annotations"], [])
        self.assertEqual(len(json.loads(self.request(self.query())[1])["annotations"]), 1)

    def test_invalid_intervals_labels_and_unknown_videos_rejected(self):
        for changes in ({"start_sec": -1}, {"start_sec": 1.25}, {"end_sec": 2.001},
                        {"end_sec": True}, {"end_sec": float("nan")}, {"label": " "},
                        {"label": "a\x00b"}, {"start_sec": "0.5"}):
            with self.subTest(changes=changes):
                self.assertEqual(self.request("/api/annotations", {**self.payload, **changes}, authorized=True)[0], 400)
        self.assertEqual(self.request("/api/annotations", {**self.payload, "video_id": "missing"}, authorized=True)[0], 404)
        for route in ("/api/annotations", "/api/annotations/export", "/api/annotations/video"):
            self.assertEqual(self.request(self.query(route, "missing"))[0], 404)
            self.assertEqual(self.request(route)[0], 400)
            self.assertEqual(self.request(route + "?video_id=a&video_id=b")[0], 400)
        self.assertEqual(json.loads(self.request(self.query())[1])["annotations"], [])

    def test_duplicate_rejected_and_overlap_with_different_label_allowed(self):
        self.create()
        self.assertEqual(self.request("/api/annotations", self.payload, authorized=True)[0], 409)
        self.create(label="SUPINE", start_sec=0, end_sec=2.)
        rows = json.loads(self.request(self.query())[1])["annotations"]
        self.assertEqual(len(rows), 2)

    def test_changed_source_is_reported_without_reassigning_annotations(self):
        row = self.create()
        changed = {**self.video, "video_id": "changed-file"}
        with patch.object(app.engine, "inspect_video", return_value=changed):
            for route in ("/api/annotations", "/api/annotations/export", "/api/annotations/video"):
                self.assertEqual(self.request(self.query(route))[0], 409)
            self.assertEqual(self.request("/api/annotations", self.payload, authorized=True)[0], 409)
        self.assertEqual(app.annotation_store().list(self.video_id)[0]["id"], row["id"])

    def test_csv_is_actual_utf8_saved_data_without_local_paths(self):
        label = '=HYPERLINK("https://example.test")'
        notes = 'İlk satır, "alıntı"\nİkinci satır'
        row = self.create(label=label, notes=notes)
        status, body, headers = self.request(self.query("/api/annotations/export"))
        self.assertEqual(status, 200, body)
        self.assertTrue(body.startswith(b"\xef\xbb\xbf"))
        self.assertIn("attachment;", headers["Content-Disposition"])
        exported = list(csv.DictReader(io.StringIO(body.decode("utf-8-sig"))))
        self.assertEqual(len(exported), 1)
        self.assertEqual(exported[0]["label"], "'" + label)
        self.assertEqual(exported[0]["notes"], notes)
        self.assertEqual(exported[0]["source"], "human")
        self.assertEqual(float(exported[0]["start_sec"]), row["start_sec"])
        self.assertNotIn("path", exported[0])
        self.assertNotIn(str(Path(self.temp.name)), body.decode("utf-8-sig"))
        self.assertEqual(app.annotation_store().list(self.video_id)[0]["label"], label)

    def test_registered_annotation_video_restores_without_model_jobs(self):
        row = self.create()
        self.assertEqual(app.JOBS, [])
        app.VIDEOS.clear()
        app.restore_annotation_videos()
        self.assertIn(self.video_id, app.VIDEOS)
        status, raw, _ = self.request(self.query())
        self.assertEqual(status, 200, raw)
        self.assertEqual(json.loads(raw)["annotations"][0]["id"], row["id"])
        self.assertEqual(app.JOBS, [])

    def test_unavailable_or_changed_source_is_skipped_but_labels_survive(self):
        row = self.create()
        source = Path(self.video["path"])
        moved = source.with_suffix(".moved")
        source.rename(moved)
        app.VIDEOS.clear()
        app.restore_annotation_videos()
        self.assertNotIn(self.video_id, app.VIDEOS)
        self.assertEqual(app.annotation_store().list(self.video_id)[0]["id"], row["id"])

        moved.rename(source)
        info = source.stat()
        os.utime(source, ns=(info.st_atime_ns, info.st_mtime_ns + 1_000_000))
        app.restore_annotation_videos()
        self.assertNotIn(self.video_id, app.VIDEOS)
        self.assertEqual(app.annotation_store().list(self.video_id)[0]["id"], row["id"])

    def test_movement_catalog_default_create_and_global_persistence(self):
        status, raw, _ = self.request('/api/annotation-movements')
        self.assertEqual(status, 200, raw)
        defaults = json.loads(raw)['movements']
        self.assertEqual([m['name'] for m in defaults], ['Hareket 1', 'Hareket 2'])
        status, raw, _ = self.request('/api/annotation-movements', {}, authorized=True)
        self.assertEqual(status, 200, raw)
        added = json.loads(raw)['movement']
        self.assertEqual(added['name'], 'Hareket 3')
        result = json.loads(self.request(self.query())[1])
        other_result = json.loads(self.request(self.query(video_id=self.other['video_id']))[1])
        self.assertEqual(result['movements'], other_result['movements'])
        self.assertIn(added, result['movements'])
        self.assertEqual(app.JOBS, [])

    def test_movement_routes_require_token_origin_and_host(self):
        for route in ('/api/annotation-movements', '/api/annotation-movements/update'):
            self.assertEqual(self.request(route, {})[0], 403)
            self.assertEqual(self.request(route, {}, authorized=True,
                                         headers={'Origin':'https://unrelated.example'})[0], 403)
        self.assertEqual(self.request('/api/annotation-movements', headers={'Host':'unrelated.example'})[0], 403)

    def test_canonical_movement_rename_updates_intervals_and_csv(self):
        movement = json.loads(self.request('/api/annotation-movements')[1])['movements'][0]
        payload = {k:v for k,v in self.payload.items() if k != 'label'}
        payload['movement_id'] = movement['id']
        status, raw, _ = self.request('/api/annotations', payload, authorized=True)
        self.assertEqual(status, 200, raw)
        original = json.loads(raw)['annotation']
        self.assertEqual((original['label'], original['movement_color']), (movement['name'], movement['color']))
        update = {**movement, 'name':'Başını sağa çevirme', 'color':'#2277AA'}
        status, raw, _ = self.request('/api/annotation-movements/update', update, authorized=True)
        self.assertEqual(status, 200, raw)
        saved = json.loads(self.request(self.query())[1])['annotations'][0]
        self.assertEqual((saved['label'],saved['movement_id'],saved['movement_color']),
                         (update['name'], movement['id'], '#2277aa'))
        self.assertEqual(saved['revision'], original['revision']+1)
        self.assertEqual((saved['start_sec'], saved['end_sec']), (original['start_sec'],original['end_sec']))
        status, body, _ = self.request(self.query('/api/annotations/export'))
        exported = list(csv.DictReader(io.StringIO(body.decode('utf-8-sig'))))[0]
        self.assertEqual(exported['label'], update['name'])
        self.assertEqual(exported['movement_id'], movement['id'])
        self.assertEqual(exported['movement_color'], '#2277aa')
        self.assertEqual(self.request('/api/annotations/update', {**payload,'id':original['id'],'revision':original['revision']}, authorized=True)[0], 409)

    def test_movement_validation_duplicate_stale_and_missing(self):
        movements = json.loads(self.request('/api/annotation-movements')[1])['movements']
        for payload in ({'name':''},{'name':'bad\nname'},{'color':'red'},{'color':'#123456;display:none'}):
            self.assertEqual(self.request('/api/annotation-movements',payload,authorized=True)[0],400)
        self.assertEqual(self.request('/api/annotation-movements',{'name':movements[0]['name']},authorized=True)[0],409)
        first = movements[0]
        changed = {**first,'name':'Yeni ad'}
        self.assertEqual(self.request('/api/annotation-movements/update',changed,authorized=True)[0],200)
        self.assertEqual(self.request('/api/annotation-movements/update',changed,authorized=True)[0],409)
        self.assertEqual(self.request('/api/annotation-movements/update',{**changed,'id':'missing'},authorized=True)[0],404)
        self.assertEqual(self.request('/api/annotations',{**self.payload,'movement_id':'missing'},authorized=True)[0],404)

    def test_create_automatically_publishes_matching_csv_and_status(self):
        status, raw, _ = self.request('/api/annotations', self.payload, authorized=True)
        self.assertEqual(status, 200, raw)
        result = json.loads(raw)
        self.assertTrue(result['csv_sync']['ok'])
        self.assertEqual(result['csv']['state'], 'up_to_date')
        snapshot = Path(result['csv']['path'])
        self.assertEqual(snapshot.parent, app.DATA / 'annotations_csv')
        self.assertIn(self.video_id, snapshot.name)
        self.assertTrue(snapshot.read_bytes().startswith(b'\xef\xbb\xbf'))
        rows = list(csv.DictReader(io.StringIO(snapshot.read_text(encoding='utf-8-sig'))))
        self.assertEqual([row['id'] for row in rows], [result['annotation']['id']])
        self.assertEqual(rows[0]['notes'], self.payload['notes'])
        self.assertEqual(rows[0]['source'], 'human')
        self.assertEqual(self.request(self.query('/api/annotations/export'))[1], snapshot.read_bytes())
        loaded = json.loads(self.request(self.query())[1])
        self.assertEqual(loaded['csv'], result['csv'])
        self.assertEqual(app.JOBS, [])

    def test_update_and_delete_refresh_same_automatic_csv_without_export_click(self):
        original = self.create()
        snapshot_status = json.loads(self.request(self.query())[1])['csv']
        snapshot = Path(snapshot_status['path'])
        payload = {**self.payload, 'id':original['id'], 'revision':original['revision'],
                   'start_sec':0.4, 'label':'Başını sola çevirme', 'notes':'Güncel gözlem'}
        status, raw, _ = self.request('/api/annotations/update', payload, authorized=True)
        self.assertEqual(status, 200, raw)
        result = json.loads(raw)
        self.assertEqual(result['csv']['path'], str(snapshot))
        rows = list(csv.DictReader(io.StringIO(snapshot.read_text(encoding='utf-8-sig'))))
        self.assertEqual(len(rows), 1)
        self.assertEqual((rows[0]['label'], rows[0]['notes']), (payload['label'], payload['notes']))
        self.assertEqual(float(rows[0]['start_sec']), payload['start_sec'])
        self.assertEqual(rows[0]['id'], original['id'])
        status, raw, _ = self.request('/api/annotations/delete', {
            'video_id':self.video_id, 'id':original['id'], 'revision':result['annotation']['revision'],
        }, authorized=True)
        self.assertEqual(status, 200, raw)
        self.assertEqual(json.loads(raw)['csv']['state'], 'up_to_date')
        self.assertEqual(list(csv.DictReader(io.StringIO(snapshot.read_text(encoding='utf-8-sig')))), [])
        self.assertIn('start_sec', snapshot.read_text(encoding='utf-8-sig').splitlines()[0])
        self.assertIsNotNone(json.loads(raw)['annotation']['deleted_at'])

    def test_movement_rename_refreshes_all_affected_video_csv_files(self):
        movement = json.loads(self.request('/api/annotation-movements')[1])['movements'][0]
        originals = []
        snapshots = []
        for video in self.videos:
            status, raw, _ = self.request('/api/annotations', {
                **self.payload, 'video_id':video['video_id'], 'movement_id':movement['id'],
            }, authorized=True)
            self.assertEqual(status, 200, raw)
            result = json.loads(raw)
            originals.append(result['annotation'])
            snapshots.append(Path(result['csv']['path']))
        renamed = {**movement, 'name':'Yeni hareket adı', 'color':'#1188aa'}
        status, raw, _ = self.request('/api/annotation-movements/update', renamed, authorized=True)
        self.assertEqual(status, 200, raw)
        synced = json.loads(raw)['csv_sync']
        self.assertTrue(synced['ok'])
        self.assertEqual({item['video_id'] for item in synced['files']}, {v['video_id'] for v in self.videos})
        for original, snapshot in zip(originals, snapshots):
            rows = list(csv.DictReader(io.StringIO(snapshot.read_text(encoding='utf-8-sig'))))
            self.assertEqual(len(rows), 1)
            self.assertEqual((rows[0]['id'], rows[0]['label'], rows[0]['movement_color']),
                             (original['id'], renamed['name'], renamed['color']))
            self.assertEqual((float(rows[0]['start_sec']), float(rows[0]['end_sec'])),
                             (original['start_sec'], original['end_sec']))
        self.assertNotEqual(snapshots[0], snapshots[1])

    def test_csv_disk_failure_reports_committed_database_and_next_save_repairs_snapshot(self):
        with patch.object(app.AnnotationStore, '_write_csv', side_effect=PermissionError('private disk detail')):
            status, raw, _ = self.request('/api/annotations', self.payload, authorized=True)
        self.assertEqual(status, 200, raw)
        result = json.loads(raw)
        self.assertFalse(result['csv_sync']['ok'])
        self.assertEqual(result['csv']['state'], 'error')
        self.assertNotIn('private disk detail', raw.decode())
        original = result['annotation']
        self.assertEqual(app.annotation_store().list(self.video_id)[0]['id'], original['id'])
        loaded = json.loads(self.request(self.query())[1])
        self.assertEqual(loaded['csv']['state'], 'error')
        self.assertEqual(len(loaded['annotations']), 1)
        status, raw, _ = self.request('/api/annotations/update', {
            **self.payload, 'id':original['id'], 'revision':original['revision'], 'notes':'Onarılan CSV',
        }, authorized=True)
        self.assertEqual(status, 200, raw)
        repaired = json.loads(raw)
        self.assertTrue(repaired['csv_sync']['ok'])
        self.assertEqual(repaired['csv']['state'], 'up_to_date')
        rows = list(csv.DictReader(io.StringIO(Path(repaired['csv']['path']).read_text(encoding='utf-8-sig'))))
        self.assertEqual([(row['id'], row['notes']) for row in rows], [(original['id'], 'Onarılan CSV')])

    def test_rejected_stale_edit_leaves_automatic_snapshot_unchanged(self):
        original = self.create()
        payload = {**self.payload, 'id':original['id'], 'revision':original['revision'], 'notes':'İlk değişiklik'}
        status, raw, _ = self.request('/api/annotations/update', payload, authorized=True)
        self.assertEqual(status, 200, raw)
        current = json.loads(raw)
        snapshot = Path(current['csv']['path'])
        before = snapshot.read_bytes()
        self.assertEqual(self.request('/api/annotations/update', {**payload, 'notes':'Eski sekme'}, authorized=True)[0], 409)
        self.assertEqual(snapshot.read_bytes(), before)
        loaded = json.loads(self.request(self.query())[1])
        self.assertEqual(loaded['csv'], current['csv'])
        self.assertEqual(loaded['annotations'][0]['notes'], 'İlk değişiklik')

    def test_csv_status_read_failure_does_not_report_committed_save_as_failed(self):
        with patch.object(app.AnnotationStore, 'csv_status', side_effect=sqlite3.OperationalError('temporary status lock')):
            status, raw, _ = self.request('/api/annotations', self.payload, authorized=True)
        self.assertEqual(status, 200, raw)
        result = json.loads(raw)
        self.assertEqual(result['csv']['state'], 'error')
        self.assertFalse(result['csv_sync']['ok'])
        self.assertNotIn('temporary status lock', raw.decode())
        loaded = json.loads(self.request(self.query())[1])
        self.assertEqual([row['id'] for row in loaded['annotations']], [result['annotation']['id']])
        self.assertEqual(loaded['csv']['state'], 'up_to_date')
if __name__ == "__main__":
    unittest.main(verbosity=1)
