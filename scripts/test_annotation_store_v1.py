"""Behavior checks for human interval labels; no models or video data required."""
import codecs
import csv
import io
import sqlite3
import tempfile
import unittest
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app/pose_comparison_v1"))
from annotation_store_v1 import AnnotationConflict, AnnotationNotFound, AnnotationStore, CSV_FIELDS


class AnnotationStoreTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="annotation_store_test_")
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "nested" / "annotations.sqlite3"
        self.store = AnnotationStore(self.path)
        self.video = {"video_id": "video-a", "name": "bebek.mp4", "duration_sec": 20.0}
        self.other = {"video_id": "video-b", "name": "other.mp4", "duration_sec": 30.0}
        self.payload = {"start_sec": 1.125, "end_sec": 3.5, "label": "Başını sağa çevirme", "notes": "Gövde sırtüstü."}

    def make(self, **changes):
        return self.store.create(self.video, {**self.payload, **changes})

    def test_create_and_restart_preserve_exact_data(self):
        row = self.make(source="model", revision=99)
        self.assertEqual(row["source"], "human")
        self.assertEqual(row["revision"], 1)
        self.assertIsNone(row["deleted_at"])
        self.assertEqual((row["start_sec"], row["end_sec"], row["label"]), (1.125, 3.5, self.payload["label"]))
        self.assertEqual(AnnotationStore(self.path).list("video-a"), [row])

    def test_list_isolated_by_video_and_sorted_by_time(self):
        late = self.make(start_sec=8, end_sec=9)
        early = self.make(start_sec=0, end_sec=1)
        other = self.store.create(self.other, self.payload)
        self.assertEqual([r["id"] for r in self.store.list("video-a")], [early["id"], late["id"]])
        self.assertEqual(self.store.list("video-b"), [other])
        self.assertEqual(self.store.list("unknown"), [])

    def test_malformed_times_and_payloads_are_rejected(self):
        for value in [True, False, None, "1", [], {}, float("nan"), float("inf"), -float("inf"), 10**500]:
            for field in ["start_sec", "end_sec"]:
                with self.subTest(field=field, value=repr(value)):
                    with self.assertRaises(ValueError):
                        self.make(**{field: value})
        for payload in [None, [], "text", False]:
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                self.store.create(self.video, payload)
        self.assertEqual(self.store.list("video-a"), [])

    def test_video_time_bounds_and_zero_length(self):
        for start, end in [(-0.1, 1), (3, 3), (4, 3), (19, 20.00001), (0, 0)]:
            with self.subTest(start=start, end=end), self.assertRaises(ValueError):
                self.make(start_sec=start, end_sec=end)
        full = self.make(start_sec=0, end_sec=20)
        self.assertEqual((full["start_sec"], full["end_sec"]), (0, 20))

    def test_invalid_video_metadata(self):
        for changes in [{"video_id": ""}, {"video_id": 2}, {"name": "a\x00b"}, {"duration_sec": 0}, {"duration_sec": True}, {"duration_sec": float("nan")}]:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.store.create({**self.video, **changes}, self.payload)

    def test_label_notes_validation_and_trimming(self):
        for value in [None, [], 12, "", "   ", "x"*121, "a\nb", "a\tb", "a\x00b", "a\x85b", "a\ud800b"]:
            with self.subTest(label=value), self.assertRaises(ValueError):
                self.make(label=value)
        for value in [None, [], 12, "x"*1001, "a\x00b"]:
            with self.subTest(notes=value), self.assertRaises(ValueError):
                self.make(notes=value)
        row = self.make(label="  SUPINE  ", notes="  satır1\nsatır2\tşüpheli  ")
        self.assertEqual(row["label"], "SUPINE")
        self.assertEqual(row["notes"], "satır1\nsatır2\tşüpheli")

    def test_duplicate_rejected_but_overlap_and_other_video_allowed(self):
        self.make()
        with self.assertRaises(AnnotationConflict):
            self.make(label="  " + self.payload["label"] + "  ")
        self.make(start_sec=2, end_sec=4, label="SUPINE")
        self.make(label="SUPINE")
        self.store.create(self.other, self.payload)
        self.assertEqual(len(self.store.list("video-a")), 3)

    def test_update_retains_id_source_and_created_time(self):
        old = self.make()
        updated = self.store.update(self.video, {**self.payload, "id": old["id"], "revision": 1, "end_sec": 4.75, "label": "FRONT", "source": "model"})
        self.assertEqual(updated["id"], old["id"])
        self.assertEqual(updated["created_at"], old["created_at"])
        self.assertEqual(updated["source"], "human")
        self.assertEqual(updated["revision"], 2)
        self.assertEqual(updated["end_sec"], 4.75)
        self.assertEqual(self.store.list("video-a"), [updated])

    def test_conflicting_update_rolls_back_without_altering_record(self):
        first = self.make()
        second = self.make(label="SUPINE")
        with self.assertRaises(AnnotationConflict):
            self.store.update(self.video, {**self.payload, "id": second["id"], "revision": 1})
        self.assertEqual(self.store.list("video-a"), [first, second])

    def test_other_video_cannot_edit_or_delete_record(self):
        old = self.make()
        identity = {"id": old["id"], "revision": 1}
        with self.assertRaises(AnnotationNotFound):
            self.store.update(self.other, {**self.payload, **identity})
        with self.assertRaises(AnnotationNotFound):
            self.store.delete(self.other, identity)
        self.assertEqual(self.store.list("video-a"), [old])

    def test_stale_revisions_do_not_overwrite_or_delete_new_edit(self):
        old = self.make()
        payload = {**self.payload, "id": old["id"], "revision": 1}
        updated = self.store.update(self.video, {**payload, "label": "SUPINE"})
        with self.assertRaises(AnnotationConflict):
            self.store.update(self.video, payload)
        with self.assertRaises(AnnotationConflict):
            self.store.delete(self.video, payload)
        self.assertEqual(self.store.list("video-a"), [updated])

    def test_missing_or_invalid_identity_rejected(self):
        old = self.make()
        for identity in [{}, {"id": old["id"], "revision": True}, {"id": old["id"], "revision": 0}, {"id": old["id"], "revision": 1.0}, {"id": None, "revision": 1}]:
            with self.subTest(identity=identity), self.assertRaises(ValueError):
                self.store.delete(self.video, identity)
        with self.assertRaises(AnnotationNotFound):
            self.store.delete(self.video, {"id": "does-not-exist", "revision": 1})

    def test_softdelete_retains_data_and_allows_replacement(self):
        old = self.make()
        deleted = self.store.delete(self.video, {"id": old["id"], "revision": 1})
        self.assertEqual(deleted["revision"], 2)
        self.assertIsNotNone(deleted["deleted_at"])
        self.assertEqual(self.store.list("video-a"), [])
        with sqlite3.connect(str(self.path)) as connection:
            saved = connection.execute("SELECT label, deleted_at FROM annotations WHERE id = ?", (old["id"],)).fetchone()
        self.assertEqual(saved, (old["label"], deleted["deleted_at"]))
        with self.assertRaises(AnnotationNotFound):
            self.store.delete(self.video, {"id": old["id"], "revision": 2})
        self.make()
        self.assertEqual(len(self.store.list("video-a")), 1)

    def test_csv_quotes_unicode_multiline_and_excludes_deleted_other_video(self):
        expected = self.make(label='Baş, "sağ"', notes="Satır1\nSatır2, kontrol")
        removed = self.make(start_sec=4, end_sec=5)
        self.store.delete(self.video, {"id": removed["id"], "revision": 1})
        self.store.create(self.other, self.payload)
        data = self.store.export_csv(self.video)
        self.assertTrue(data.startswith(codecs.BOM_UTF8))
        rows = list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))
        self.assertEqual(len(rows), 1)
        self.assertEqual(list(rows[0]), list(CSV_FIELDS))
        self.assertEqual(rows[0]["label"], expected["label"])
        self.assertEqual(rows[0]["notes"], expected["notes"])
        self.assertEqual(rows[0]["source"], "human")

    def test_csv_formula_guard_does_not_change_database(self):
        video = {**self.video, "name": "=HYPERLINK(\"test\")"}
        for index, prefix in enumerate(["=", "+", "-", "@"]):
            self.store.create(video, {**self.payload, "start_sec": index, "end_sec": index+1,
                "label": prefix+"test", "notes": prefix+"note"})
        data = self.store.export_csv(video)
        rows = list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))
        for row in rows:
            self.assertTrue(row["video_name"].startswith("'="))
            self.assertTrue(row["label"].startswith("'"))
            self.assertTrue(row["notes"].startswith("'"))
        for row in self.store.list(video["video_id"]):
            self.assertNotEqual(row["label"][0], "'")
            self.assertEqual(row["video_name"], video["name"])

    def test_empty_csv_still_contains_headers(self):
        data = self.store.export_csv(self.video).decode("utf-8-sig")
        self.assertEqual(list(csv.reader(io.StringIO(data))), [list(CSV_FIELDS)])

    def test_video_registry_persists_without_model_analysis(self):
        video = {**self.video, "path": "/tmp/kişisel kayıt/bebek sağa.mp4", "fps": 29.97,
                 "width": 576, "height": 1024, "frames": 600,
                 "metadata": {"custom": True, "labels": ["örnek", "gövde"]}}
        remembered = self.store.remember_video(video)
        self.assertEqual(remembered, video)
        new_store = AnnotationStore(self.path)
        self.assertEqual(new_store.registered_videos(), [video])
        self.assertEqual(new_store.list(video["video_id"]), [])

    def test_video_registry_upsert_preserves_other_videos(self):
        first = {**self.video, "path": "/tmp/first.mp4"}
        other = {**self.other, "path": "/tmp/other.mp4"}
        self.store.remember_video(first)
        self.store.remember_video(other)
        changed = {**first, "path": "/tmp/moved/first.mp4", "fps": 30.0}
        self.store.remember_video(changed)
        self.assertEqual(self.store.registered_videos(), [changed, other])

    def test_video_registry_rejects_invalid_metadata_and_keeps_old_record(self):
        valid = {**self.video, "path": "/tmp/no-file-required.mp4"}
        self.store.remember_video(valid)
        invalid = [{k: v for k, v in valid.items() if k != "path"},
                   {**valid, "path": None}, {**valid, "path": ""},
                   {**valid, "path": "  "}, {**valid, "path": []},
                   {**valid, "path": "bad\x00path"},
                   {**valid, "duration_sec": float("nan")},
                   {**valid, "duration_sec": True},
                   {**valid, "extra": object()}, {**valid, "fps": float("inf")},
                   {**valid, "extra": "\ud800"}]
        for video in invalid:
            with self.subTest(video=repr(video)), self.assertRaises(ValueError):
                self.store.remember_video(video)
        self.assertEqual(self.store.registered_videos(), [valid])

    def test_video_registry_path_never_appears_in_annotation_csv(self):
        video = {**self.video, "path": "/private/kişisel/yalnız-yerel.mp4"}
        self.store.remember_video(video)
        self.store.create(video, self.payload)
        exported = self.store.export_csv(video).decode("utf-8-sig")
        self.assertNotIn(video["path"], exported)
        self.assertNotIn("path", next(csv.reader(io.StringIO(exported))))

    def test_default_movements_are_persistent_and_not_recreated_after_rename(self):
        movements = self.store.list_movements()
        self.assertEqual([m['name'] for m in movements], ['Hareket 1', 'Hareket 2'])
        self.assertEqual(len({m['color'] for m in movements}), 2)
        changed = self.store.update_movement({**movements[0], 'name': 'Başını sağa çevirme'})
        reopened = AnnotationStore(self.path)
        self.assertEqual(reopened.list_movements(), [changed, movements[1]])
        self.assertIsNone(reopened.migration_backup)
        added = reopened.create_movement({})
        self.assertEqual(added['name'], 'Hareket 3')
        self.assertEqual(reopened.create_movement({})['name'], 'Hareket 4')

    def test_movement_identity_controls_label_and_color(self):
        movement = self.store.list_movements()[0]
        row = self.make(movement_id=movement['id'], label='Forged name')
        self.assertEqual(row['label'], movement['name'])
        self.assertEqual(row['movement_color'], movement['color'])
        self.assertEqual(row['movement_id'], movement['id'])
        second = self.store.list_movements()[1]
        changed = self.store.update(self.video, {**self.payload, 'id': row['id'], 'revision': row['revision'],
                                   'movement_id': second['id'], 'label': 'Ignored again'})
        self.assertEqual((changed['label'], changed['movement_id']), (second['name'], second['id']))
        with self.assertRaises(AnnotationNotFound):
            self.make(movement_id='missing')
        with self.assertRaises(ValueError):
            self.make(movement_id=None)

    def test_movement_rename_updates_all_active_videos_and_csv_without_changing_times(self):
        movement = self.store.list_movements()[0]
        first = self.make(movement_id=movement['id'])
        second = self.store.create(self.other, {**self.payload, 'movement_id': movement['id']})
        tombstone = self.make(start_sec=5, end_sec=6, movement_id=movement['id'])
        self.store.delete(self.video, {'id': tombstone['id'], 'revision': 1})
        renamed = self.store.update_movement({**movement, 'name': 'SUPINE', 'color': '#2255AA'})
        self.assertEqual(renamed['color'], '#2255aa')
        for old, video in [(first, self.video), (second, self.other)]:
            row = self.store.list(video['video_id'])[0]
            self.assertEqual(row['id'], old['id'])
            self.assertEqual((row['start_sec'], row['end_sec']), (old['start_sec'], old['end_sec']))
            self.assertEqual(row['source'], 'human')
            self.assertEqual(row['created_at'], old['created_at'])
            self.assertEqual(row['revision'], old['revision'] + 1)
            self.assertEqual((row['label'], row['movement_color']), ('SUPINE', '#2255aa'))
            exported = list(csv.DictReader(io.StringIO(self.store.export_csv(video).decode('utf-8-sig'))))[0]
            self.assertEqual((exported['label'], exported['movement_id'], exported['movement_color']),
                             ('SUPINE', movement['id'], '#2255aa'))
        with self.assertRaises(AnnotationConflict):
            self.store.update(self.video, {**self.payload, 'id': first['id'], 'revision': first['revision']})
        with sqlite3.connect(self.path) as connection:
            self.assertEqual(connection.execute('SELECT label FROM annotations WHERE id = ?', (tombstone['id'],)).fetchone()[0], 'Hareket 1')

    def test_movement_conflicts_validation_and_rollback(self):
        first, second = self.store.list_movements()
        self.make(movement_id=first['id'])
        with self.assertRaises(AnnotationConflict):
            self.store.update_movement({**first, 'name': second['name']})
        self.assertEqual(self.store.list_movements(), [first, second])
        for payload in [{'name': ''}, {'name': 'bad\nname'}, {'name': 'x'*121},
                        {'color': 'red'}, {'color': '#123'}, {'color': '#abcdef;display:none'},
                        {'color': None}, {'name': None}]:
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                self.store.create_movement(payload)
        with self.assertRaises(AnnotationConflict):
            self.store.create_movement({'name': first['name']})
        updated = self.store.update_movement({**first, 'name': 'Baş dönüşü'})
        with self.assertRaises(AnnotationConflict):
            self.store.update_movement({**first, 'name': 'Eski istemci'})
        with self.assertRaises(AnnotationNotFound):
            self.store.update_movement({**updated, 'id': 'missing'})
        self.assertEqual(self.store.list_movements()[0], updated)

    def test_migration_backs_up_legacy_data_once_and_preserves_exact_labels(self):
        path = Path(self.temp.name) / 'legacy.sqlite3'
        rows = [
            ('legacy-a', 'a', 'bebek.mp4', 10., .25, 2.75, 'SUPINE', 'İlk not', 'human', 'old-created', 'old-updated', 4, None),
            ('legacy-b', 'a', 'bebek.mp4', 10., 3., 4., 'supine', '', 'human', 'old-created', 'old-updated', 2, 'old-deleted'),
        ]
        with sqlite3.connect(path) as connection:
            connection.execute('''CREATE TABLE annotations (
                id TEXT PRIMARY KEY, video_id TEXT, video_name TEXT, video_duration_sec REAL,
                start_sec REAL, end_sec REAL, label TEXT, notes TEXT, source TEXT,
                created_at TEXT, updated_at TEXT, revision INTEGER, deleted_at TEXT)''')
            connection.executemany('INSERT INTO annotations VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)', rows)
        migrated = AnnotationStore(path)
        self.assertTrue(migrated.migration_backup.is_file())
        with sqlite3.connect(migrated.migration_backup) as connection:
            self.assertEqual(connection.execute('SELECT * FROM annotations ORDER BY id').fetchall(), rows)
            self.assertNotIn('movement_id', {r[1] for r in connection.execute('PRAGMA table_info(annotations)')})
        with sqlite3.connect(path) as connection:
            old_fields = ','.join(('id','video_id','video_name','video_duration_sec','start_sec','end_sec','label','notes','source','created_at','updated_at','revision','deleted_at'))
            self.assertEqual(connection.execute(f'SELECT {old_fields} FROM annotations ORDER BY id').fetchall(), rows)
            self.assertEqual(connection.execute('SELECT COUNT(*) FROM annotations WHERE movement_id IS NULL').fetchone()[0], 0)
        names = [m['name'] for m in migrated.list_movements()]
        self.assertIn('SUPINE', names); self.assertIn('supine', names)
        before = migrated.list('a')
        backups = list((path.parent/'annotation_backups').iterdir())
        reopened = AnnotationStore(path)
        self.assertEqual(reopened.list('a'), before)
        self.assertEqual(list((path.parent/'annotation_backups').iterdir()), backups)
        self.assertIsNone(reopened.migration_backup)

    def test_color_only_change_preserves_annotation_revision(self):
        movement = self.store.list_movements()[0]
        row = self.make(movement_id=movement['id'])
        changed = self.store.update_movement({**movement, 'color': '#112233'})
        self.assertEqual(changed['revision'], movement['revision'] + 1)
        saved = self.store.list(self.video['video_id'])[0]
        self.assertEqual(saved['movement_color'], '#112233')
        self.assertEqual(saved['revision'], row['revision'])

    def test_automatic_csv_tracks_create_update_and_softdelete(self):
        row = self.make()
        status = self.store.csv_status(self.video['video_id'])
        path = Path(status['path'])
        self.assertEqual(status['state'], 'up_to_date')
        self.assertTrue(status['filename'].startswith('bebek_'))
        self.assertEqual(path.parent, self.path.parent/'annotations_csv')
        self.assertEqual(path.read_bytes(), self.store.export_csv(self.video))
        self.assertTrue(path.read_bytes().startswith(codecs.BOM_UTF8))
        changed = self.store.update(self.video, {**self.payload, 'id': row['id'], 'revision': 1,
                                                'end_sec': 4.125, 'notes': 'İkinci satır\nKontrol'})
        self.assertEqual(path.read_bytes(), self.store.export_csv(self.video))
        parsed = list(csv.DictReader(io.StringIO(path.read_text(encoding='utf-8-sig'))))
        self.assertEqual((parsed[0]['end_sec'], parsed[0]['revision'], parsed[0]['notes']),
                         ('4.125', '2', 'İkinci satır\nKontrol'))
        self.store.delete(self.video, {'id': changed['id'], 'revision': changed['revision']})
        self.assertEqual(list(csv.reader(io.StringIO(path.read_text(encoding='utf-8-sig')))), [list(CSV_FIELDS)])
        with sqlite3.connect(self.path) as connection:
            self.assertIsNotNone(connection.execute('SELECT deleted_at FROM annotations WHERE id=?', (row['id'],)).fetchone()[0])
        self.assertTrue(self.store.last_export_status['ok'])

    def test_movement_rename_and_color_refresh_every_affected_video_snapshot(self):
        movement = self.store.list_movements()[0]
        original = [self.make(movement_id=movement['id']),
                    self.store.create(self.other, {**self.payload, 'movement_id': movement['id']})]
        changed = self.store.update_movement({**movement, 'name': 'Yan yatış', 'color': '#123ABC'})
        self.assertEqual(len(self.store.last_export_status['files']), 2)
        for video, old in zip([self.video, self.other], original):
            path = Path(self.store.csv_status(video['video_id'])['path'])
            self.assertEqual(path.read_bytes(), self.store.export_csv(video))
            parsed = list(csv.DictReader(io.StringIO(path.read_text(encoding='utf-8-sig'))))[0]
            self.assertEqual((parsed['label'], parsed['movement_color']), ('Yan yatış', '#123abc'))
            self.assertEqual((float(parsed['start_sec']), float(parsed['end_sec'])), (old['start_sec'], old['end_sec']))
        self.store.update_movement({**changed, 'color': '#456DEF'})
        for video in [self.video, self.other]:
            parsed = list(csv.DictReader(io.StringIO(Path(self.store.csv_status(video['video_id'])['path']).read_text(encoding='utf-8-sig'))))[0]
            self.assertEqual(parsed['movement_color'], '#456def')
            self.assertEqual(parsed['revision'], '2')

    def test_csv_failure_keeps_committed_data_and_survives_restart_for_retry(self):
        old = self.make()
        old_status = self.store.csv_status(self.video['video_id'])
        path = Path(old_status['path'])
        before = path.read_bytes()
        def fail_after_commit(_path, _payload):
            with sqlite3.connect(self.path) as connection:
                saved = connection.execute('SELECT notes, revision FROM annotations WHERE id=?', (old['id'],)).fetchone()
            self.assertEqual(saved, ('Yeni not', 2))
            raise PermissionError('private path must not leak')
        with patch.object(self.store, '_write_csv', side_effect=fail_after_commit):
            row = self.store.update(self.video, {**self.payload, 'id': old['id'], 'revision': 1, 'notes': 'Yeni not'})
        self.assertEqual(row['revision'], 2)
        self.assertFalse(self.store.last_export_status['ok'])
        self.assertEqual(self.store.csv_status(self.video['video_id'])['state'], 'error')
        self.assertEqual(path.read_bytes(), before)
        self.assertNotIn('private path', str(self.store.last_export_status))
        reopened = AnnotationStore(self.path)
        self.assertEqual(reopened.list(self.video['video_id']), [row])
        self.assertEqual(reopened.csv_status(self.video['video_id'])['state'], 'error')
        result = reopened.sync_exports([self.video['video_id']])
        self.assertTrue(result['ok'])
        self.assertEqual(path.read_bytes(), reopened.export_csv(self.video))
        self.assertEqual(reopened.list(self.video['video_id']), [row])
        self.assertEqual(reopened.csv_status(self.video['video_id'])['state'], 'up_to_date')

    def test_atomic_replace_failure_preserves_old_csv_and_cleans_temporary_file(self):
        old = self.make()
        path = Path(self.store.csv_status(self.video['video_id'])['path'])
        before = path.read_bytes()
        with patch('annotation_store_v1.os.replace', side_effect=OSError('test disk failure')):
            updated = self.store.update(self.video, {**self.payload, 'id': old['id'], 'revision': 1, 'end_sec': 4})
        self.assertEqual(updated['revision'], 2)
        self.assertEqual(path.read_bytes(), before)
        self.assertEqual(list(path.parent.iterdir()), [path])
        self.assertEqual(self.store.csv_status(self.video['video_id'])['state'], 'error')
        self.assertTrue(self.store.sync_exports([self.video['video_id']])['ok'])
        self.assertEqual(path.read_bytes(), self.store.export_csv(self.video))

    def test_status_and_download_do_not_create_files_implicitly(self):
        folder = self.path.parent/'annotations_csv'
        with patch.object(self.store, '_write_csv') as write:
            self.assertEqual(self.store.csv_status('unknown')['state'], 'not_created')
            self.assertEqual(self.store.csv_status(self.video['video_id'])['state'], 'not_created')
            self.store.export_csv(self.video)
            self.store.list(self.video['video_id'])
            self.store.list_movements()
        write.assert_not_called()
        self.assertFalse(folder.exists())

    def test_explicit_backfill_creates_empty_and_existing_video_csvs_without_rewriting_annotations(self):
        row = self.make()
        empty = {**self.other, 'path': '/tmp/no-source-read-needed.mp4'}
        self.store.remember_video(empty)
        with sqlite3.connect(self.path) as connection:
            connection.execute('DELETE FROM annotation_csv_exports')
        for path in (self.path.parent/'annotations_csv').glob('*.csv'):
            path.unlink()
        result = AnnotationStore(self.path).sync_exports()
        self.assertTrue(result['ok'])
        self.assertEqual({item['video_id'] for item in result['files']}, {'video-a', 'video-b'})
        self.assertEqual(self.store.list(self.video['video_id']), [row])
        empty_path = Path(self.store.csv_status(self.other['video_id'])['path'])
        self.assertEqual(list(csv.reader(io.StringIO(empty_path.read_text(encoding='utf-8-sig')))), [list(CSV_FIELDS)])

    def test_missing_csv_is_reported_and_explicit_retry_repairs_it(self):
        row = self.make()
        path = Path(self.store.csv_status(self.video['video_id'])['path'])
        path.unlink()
        self.assertEqual(self.store.csv_status(self.video['video_id'])['state'], 'not_created')
        self.assertFalse(path.exists())
        self.assertTrue(self.store.sync_exports([self.video['video_id']])['ok'])
        self.assertEqual(self.store.list(self.video['video_id']), [row])
        self.assertEqual(path.read_bytes(), self.store.export_csv(self.video))

    def test_snapshot_filenames_do_not_follow_video_name_or_identity_paths(self):
        video = {**self.video, 'video_id': '../../outside/şüpheli', 'name': '../Bebek deneme.ş.mp4'}
        self.store.create(video, self.payload)
        status = self.store.csv_status(video['video_id'])
        path = Path(status['path'])
        self.assertEqual(path.resolve().parent, (self.path.parent/'annotations_csv').resolve())
        self.assertRegex(path.name, r'^Bebek_deneme_s_[a-f0-9]{64}\.csv$')
        second = {**video, 'video_id': '../different'}
        self.store.create(second, self.payload)
        self.assertNotEqual(status['filename'], self.store.csv_status(second['video_id'])['filename'])

    def test_concurrent_saves_leave_one_complete_current_snapshot(self):
        def save(index):
            store = AnnotationStore(self.path)
            return store.create(self.video, {**self.payload, 'start_sec': index, 'end_sec': index+.5})
        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(save, range(8)))
        status = self.store.csv_status(self.video['video_id'])
        self.assertEqual(status['state'], 'up_to_date')
        path = Path(status['path'])
        self.assertEqual(path.read_bytes(), self.store.export_csv(self.video))
        rows = list(csv.DictReader(io.StringIO(path.read_text(encoding='utf-8-sig'))))
        self.assertEqual({row['id'] for row in rows}, {row['id'] for row in results})
        self.assertEqual(list(path.parent.iterdir()), [path])

    def test_unknown_backfill_target_is_rejected_without_creating_files(self):
        with self.assertRaises(AnnotationNotFound):
            self.store.sync_exports(['missing'])
        with self.assertRaises(ValueError):
            self.store.sync_exports('video-a')
        self.assertFalse((self.path.parent/'annotations_csv').exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
