"""Local human video-interval annotations, separate from pose/model outputs.

Only Python's standard library is used. The database retains deleted records;
list/export return active records. Time intervals use seconds and [start, end).
"""
from __future__ import annotations

import csv
import colorsys
import hashlib
import io
import json
import math
import os
import re
import sqlite3
import tempfile
import threading
import unicodedata
import uuid
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path


class AnnotationConflict(ValueError):
    """The record changed, or an identical active annotation already exists."""


class AnnotationNotFound(KeyError):
    """No active annotation exists for this video and record ID."""


CSV_FIELDS = (
    "id", "video_id", "video_name", "video_duration_sec", "start_sec", "end_sec",
    "label", "notes", "source", "created_at", "updated_at", "revision",
    "movement_id", "movement_color",
)

_SCHEMA_LOCK = threading.RLock()
_CSV_LOCK = threading.RLock()


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def _text(value, field, maximum, *, empty=False, multiline=False):
    if not isinstance(value, str):
        raise ValueError(f"{field} metin olmalı.")
    if any(unicodedata.category(c) == "Cs" or
           (unicodedata.category(c) == "Cc" and
            not (multiline and c in "\n\r\t")) for c in value):
        raise ValueError(f"{field} geçersiz kontrol karakteri içeriyor.")
    value = value.strip()
    if (not empty and not value) or len(value) > maximum:
        raise ValueError(f"{field} {'0' if empty else '1'}–{maximum} karakter olmalı.")
    return value


def _number(value, field):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} sayısal olmalı.")
    try:
        result = float(value)
    except (OverflowError, ValueError):
        raise ValueError(f"{field} sonlu bir sayı olmalı.") from None
    if not math.isfinite(result):
        raise ValueError(f"{field} sonlu bir sayı olmalı.")
    return result


def _video(video):
    if not isinstance(video, dict):
        raise ValueError("Video bilgisi geçersiz.")
    video_id = _text(video.get("video_id"), "Video kimliği", 256)
    name = _text(video.get("name"), "Video adı", 512)
    duration = _number(video.get("duration_sec"), "Video süresi")
    if duration <= 0:
        raise ValueError("Video süresi sıfırdan büyük olmalı.")
    return video_id, name, duration


def _interval(payload, duration):
    if not isinstance(payload, dict):
        raise ValueError("Anotasyon bilgisi geçersiz.")
    start = _number(payload.get("start_sec"), "Başlangıç")
    end = _number(payload.get("end_sec"), "Bitiş")
    if not 0 <= start < end <= duration:
        raise ValueError("Aralık 0 ≤ başlangıç < bitiş ≤ video süresi olmalı.")
    notes = _text(payload.get("notes", ""), "Not", 1000, empty=True, multiline=True)
    return start, end, notes


def _identity(payload):
    if not isinstance(payload, dict):
        raise ValueError("Anotasyon bilgisi geçersiz.")
    record_id = _text(payload.get("id"), "Anotasyon kimliği", 64)
    revision = payload.get("revision")
    if isinstance(revision, bool) or not isinstance(revision, int) or revision < 1:
        raise ValueError("Geçerli anotasyon sürümü gerekli.")
    return record_id, revision


def _csv_text(value):
    """Keep source text intact; guard spreadsheet formulas only in CSV output."""
    if isinstance(value, str) and (
        value.lstrip().startswith(("=", "+", "-", "@")) or
        value.startswith(("\t", "\r", "\n"))
    ):
        return "'" + value
    return value


def _color(value):
    if not isinstance(value, str) or not re.fullmatch(r"#[0-9a-fA-F]{6}", value):
        raise ValueError("Hareket rengi #RRGGBB biçiminde olmalı.")
    return value.lower()


def _default_color(ordinal):
    # A persistent category receives one color; it is not recomputed per video.
    palette = ("#b34d68", "#447cba", "#43866c", "#aa783c", "#8266ad", "#3c8b96")
    if ordinal <= len(palette):
        return palette[ordinal - 1]
    red, green, blue = colorsys.hsv_to_rgb((ordinal * 0.618033988749895) % 1, .58, .72)
    return "#" + "".join(f"{round(component * 255):02x}" for component in (red, green, blue))


class AnnotationStore:
    def __init__(self, db_path):
        self.db_path = Path(db_path).expanduser()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.migration_backup = None
        self.last_export_status = {"ok": True, "files": [], "errors": []}
        with _SCHEMA_LOCK:
            self._initialize()

    def _backup_before_migration(self):
        folder = self.db_path.parent / "annotation_backups"
        folder.mkdir(exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        path = folder / f"{self.db_path.stem}_before_movements_{stamp}_{uuid.uuid4().hex[:8]}.sqlite3"
        with path.open("xb"):
            pass
        with closing(sqlite3.connect(str(self.db_path))) as source:
            with closing(sqlite3.connect(str(path))) as destination:
                source.backup(destination)
        self.migration_backup = path

    def _initialize(self):
        if self.db_path.is_file():
            with self._connection() as connection:
                columns = {row["name"] for row in connection.execute("PRAGMA table_info(annotations)")}
            if columns and "movement_id" not in columns:
                self._backup_before_migration()
        with self._connection(write=True) as connection:
            existing_catalog = connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'movements'"
            ).fetchone() is not None
            connection.execute("""
                CREATE TABLE IF NOT EXISTS movements (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL UNIQUE,
                    color TEXT NOT NULL,
                    ordinal INTEGER NOT NULL UNIQUE,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    revision INTEGER NOT NULL CHECK (revision >= 1)
                )
            """)
            connection.execute("""
                CREATE TABLE IF NOT EXISTS annotations (
                    id TEXT PRIMARY KEY,
                    video_id TEXT NOT NULL,
                    video_name TEXT NOT NULL,
                    video_duration_sec REAL NOT NULL CHECK (video_duration_sec > 0),
                    start_sec REAL NOT NULL CHECK (start_sec >= 0),
                    end_sec REAL NOT NULL CHECK (end_sec > start_sec AND end_sec <= video_duration_sec),
                    label TEXT NOT NULL,
                    notes TEXT NOT NULL DEFAULT '',
                    source TEXT NOT NULL CHECK (source = 'human'),
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    revision INTEGER NOT NULL CHECK (revision >= 1),
                    deleted_at TEXT,
                    movement_id TEXT REFERENCES movements(id)
                )
            """)
            columns = {row["name"] for row in connection.execute("PRAGMA table_info(annotations)")}
            if "movement_id" not in columns:
                connection.execute("ALTER TABLE annotations ADD COLUMN movement_id TEXT REFERENCES movements(id)")
            if not existing_catalog:
                self._add_movement(connection, "Hareket 1")
                self._add_movement(connection, "Hareket 2")
            # Legacy labels are attached by exact name; source labels and times stay intact.
            for row in connection.execute(
                "SELECT DISTINCT label FROM annotations WHERE movement_id IS NULL ORDER BY label"
            ).fetchall():
                movement = self._find_or_add_movement(connection, row["label"])
                connection.execute("UPDATE annotations SET movement_id = ? WHERE movement_id IS NULL AND label = ?",
                                   (movement["id"], row["label"]))
            connection.execute("""
                CREATE UNIQUE INDEX IF NOT EXISTS active_annotation_identity
                ON annotations (video_id, start_sec, end_sec, label)
                WHERE deleted_at IS NULL
            """)
            connection.execute("""
                CREATE INDEX IF NOT EXISTS annotation_video
                ON annotations (video_id, start_sec)
            """)
            connection.execute("""
                CREATE TABLE IF NOT EXISTS video_sources (
                    video_id TEXT PRIMARY KEY,
                    metadata_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
            """)
            connection.execute("""
                CREATE TABLE IF NOT EXISTS annotation_csv_exports (
                    video_id TEXT PRIMARY KEY,
                    video_name TEXT NOT NULL,
                    csv_filename TEXT NOT NULL UNIQUE,
                    pending INTEGER NOT NULL DEFAULT 1 CHECK (pending IN (0, 1)),
                    exported_at TEXT,
                    last_error TEXT
                )
            """)

    @contextmanager
    def _connection(self, *, write=False):
        connection = sqlite3.connect(str(self.db_path), timeout=10)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        try:
            if write:
                connection.execute("BEGIN IMMEDIATE")
            yield connection
            if write:
                connection.commit()
        except Exception:
            if write:
                connection.rollback()
            raise
        finally:
            connection.close()

    @staticmethod
    def _movement(connection, movement_id):
        movement_id = _text(movement_id, "Hareket kimliği", 64)
        row = connection.execute("SELECT * FROM movements WHERE id = ?", (movement_id,)).fetchone()
        if row is None:
            raise AnnotationNotFound("Hareket bulunamadı; listeyi yenileyin.")
        return row

    @staticmethod
    def _add_movement(connection, name=None, color=None):
        ordinal = connection.execute("SELECT COALESCE(MAX(ordinal), 0) + 1 FROM movements").fetchone()[0]
        if name is None:
            candidate = ordinal
            while connection.execute("SELECT 1 FROM movements WHERE name = ?", (f"Hareket {candidate}",)).fetchone():
                candidate += 1
            name = f"Hareket {candidate}"
        stamp, identity = _now(), uuid.uuid4().hex
        connection.execute(
            "INSERT INTO movements (id, name, color, ordinal, created_at, updated_at, revision) "
            "VALUES (?, ?, ?, ?, ?, ?, 1)",
            (identity, name, color or _default_color(ordinal), ordinal, stamp, stamp),
        )
        return connection.execute("SELECT * FROM movements WHERE id = ?", (identity,)).fetchone()

    @classmethod
    def _find_or_add_movement(cls, connection, name):
        row = connection.execute("SELECT * FROM movements WHERE name = ?", (name,)).fetchone()
        return row if row is not None else cls._add_movement(connection, name)

    @classmethod
    def _payload_movement(cls, connection, payload):
        if "movement_id" in payload:
            return cls._movement(connection, payload["movement_id"])
        label = _text(payload.get("label"), "Etiket", 120)
        return cls._find_or_add_movement(connection, label)

    @staticmethod
    def _record(connection, record_id):
        return dict(connection.execute(
            "SELECT a.*, m.color AS movement_color FROM annotations a "
            "LEFT JOIN movements m ON m.id = a.movement_id WHERE a.id = ?", (record_id,),
        ).fetchone())

    def list_movements(self):
        with self._connection() as connection:
            return [dict(row) for row in connection.execute("SELECT * FROM movements ORDER BY ordinal")]

    def create_movement(self, payload):
        if not isinstance(payload, dict):
            raise ValueError("Hareket bilgisi geçersiz.")
        name = _text(payload["name"], "Hareket adı", 120) if "name" in payload else None
        color = _color(payload["color"]) if "color" in payload else None
        try:
            with self._connection(write=True) as connection:
                return dict(self._add_movement(connection, name, color))
        except sqlite3.IntegrityError as exc:
            if "UNIQUE constraint failed" in str(exc):
                raise AnnotationConflict("Bu hareket adı zaten kullanılıyor.") from None
            raise

    def update_movement(self, payload):
        record_id, revision = _identity(payload)
        name = _text(payload.get("name"), "Hareket adı", 120)
        color = _color(payload.get("color"))
        try:
            with self._connection(write=True) as connection:
                old = self._movement(connection, record_id)
                if old["revision"] != revision:
                    raise AnnotationConflict("Hareket değiştirilmiş; listeyi yenileyip tekrar deneyin.")
                affected = connection.execute(
                    "SELECT video_id, MIN(video_name) AS video_name FROM annotations "
                    "WHERE movement_id = ? AND deleted_at IS NULL GROUP BY video_id", (record_id,),
                ).fetchall()
                stamp = _now()
                connection.execute("UPDATE movements SET name = ?, color = ?, updated_at = ?, revision = revision + 1 WHERE id = ?",
                                   (name, color, stamp, record_id))
                if old["name"] != name:
                    connection.execute(
                        "UPDATE annotations SET label = ?, updated_at = ?, revision = revision + 1 "
                        "WHERE movement_id = ? AND deleted_at IS NULL", (name, stamp, record_id),
                    )
                result = dict(self._movement(connection, record_id))
                for row in affected:
                    self._queue_csv(connection, row["video_id"], row["video_name"])
        except sqlite3.IntegrityError as exc:
            if "UNIQUE constraint failed" in str(exc):
                raise AnnotationConflict("Bu hareket adı zaten kullanılıyor.") from None
            raise
        self._refresh_csv([row["video_id"] for row in affected])
        return result

    @staticmethod
    def _existing(connection, video_id, record_id, revision):
        row = connection.execute(
            "SELECT * FROM annotations WHERE id = ? AND video_id = ? AND deleted_at IS NULL",
            (record_id, video_id),
        ).fetchone()
        if row is None:
            raise AnnotationNotFound("Bu videoya ait aktif anotasyon bulunamadı.")
        if row["revision"] != revision:
            raise AnnotationConflict("Kayıt değişmiş. Listeyi yenileyip tekrar deneyin.")
        return row

    def list(self, video_id):
        video_id = _text(video_id, "Video kimliği", 256)
        with self._connection() as connection:
            return self._active_rows(connection, video_id)

    @staticmethod
    def _active_rows(connection, video_id):
        rows = connection.execute(
            "SELECT a.*, m.color AS movement_color FROM annotations a "
            "LEFT JOIN movements m ON m.id = a.movement_id "
            "WHERE a.video_id = ? AND a.deleted_at IS NULL "
            "ORDER BY a.start_sec, a.end_sec, a.created_at, a.id", (video_id,),
        ).fetchall()
        return [dict(row) for row in rows]

    def remember_video(self, video):
        """Persist server-inspected source metadata without running a pose model.

        Paths are trusted server metadata, not a user-provided path allowlist.
        Checking that the source still exists/belongs to this ID is the caller's
        responsibility when reloading; a missing file must not erase its labels.
        """
        video_id, name, duration = _video(video)
        _text(video.get("path"), "Video yolu", 8192)
        metadata = {**video, "video_id": video_id, "name": name, "duration_sec": duration}
        try:
            encoded = json.dumps(metadata, ensure_ascii=False, allow_nan=False)
            encoded.encode("utf-8")
        except (TypeError, ValueError):
            raise ValueError("Video bilgileri geçerli JSON verisi olmalı.") from None
        with self._connection(write=True) as connection:
            connection.execute(
                "INSERT INTO video_sources (video_id, metadata_json, updated_at) VALUES (?, ?, ?) "
                "ON CONFLICT(video_id) DO UPDATE SET metadata_json = excluded.metadata_json, "
                "updated_at = excluded.updated_at", (video_id, encoded, _now()),
            )
        return metadata

    def registered_videos(self):
        """Return stored video metadata, including sources never model-analyzed."""
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT metadata_json FROM video_sources ORDER BY video_id"
            ).fetchall()
            return [json.loads(row["metadata_json"]) for row in rows]

    def create(self, video, payload):
        video_id, name, duration = _video(video)
        start, end, notes = _interval(payload, duration)
        record_id, timestamp = uuid.uuid4().hex, _now()
        try:
            with self._connection(write=True) as connection:
                movement = self._payload_movement(connection, payload)
                connection.execute(
                    "INSERT INTO annotations "
                    "(id, video_id, video_name, video_duration_sec, start_sec, end_sec, label, notes, "
                    "source, created_at, updated_at, revision, movement_id) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (record_id, video_id, name, duration, start, end, movement["name"], notes,
                     "human", timestamp, timestamp, 1, movement["id"]),
                )
                result = self._record(connection, record_id)
                self._queue_csv(connection, video_id, name)
        except sqlite3.IntegrityError as exc:
            if "UNIQUE constraint failed" in str(exc):
                raise AnnotationConflict("Aynı aralık ve etiket zaten kayıtlı.") from None
            raise
        self._refresh_csv([video_id])
        return result

    def update(self, video, payload):
        video_id, name, duration = _video(video)
        record_id, revision = _identity(payload)
        start, end, notes = _interval(payload, duration)
        try:
            with self._connection(write=True) as connection:
                self._existing(connection, video_id, record_id, revision)
                movement = self._payload_movement(connection, payload)
                connection.execute(
                    "UPDATE annotations SET video_name = ?, video_duration_sec = ?, start_sec = ?, "
                    "end_sec = ?, label = ?, notes = ?, updated_at = ?, revision = revision + 1, movement_id = ? "
                    "WHERE id = ? AND video_id = ? AND revision = ? AND deleted_at IS NULL",
                    (name, duration, start, end, movement["name"], notes, _now(), movement["id"], record_id, video_id, revision),
                )
                result = self._record(connection, record_id)
                self._queue_csv(connection, video_id, name)
        except sqlite3.IntegrityError as exc:
            if "UNIQUE constraint failed" in str(exc):
                raise AnnotationConflict("Aynı aralık ve etiket zaten kayıtlı.") from None
            raise
        self._refresh_csv([video_id])
        return result

    def delete(self, video, payload):
        video_id, name, _duration = _video(video)
        record_id, revision = _identity(payload)
        timestamp = _now()
        with self._connection(write=True) as connection:
            self._existing(connection, video_id, record_id, revision)
            connection.execute(
                "UPDATE annotations SET deleted_at = ?, updated_at = ?, revision = revision + 1 "
                "WHERE id = ? AND video_id = ? AND revision = ? AND deleted_at IS NULL",
                (timestamp, timestamp, record_id, video_id, revision),
            )
            result = self._record(connection, record_id)
            self._queue_csv(connection, video_id, name)
        self._refresh_csv([video_id])
        return result

    def export_csv(self, video):
        video_id, _name, _duration = _video(video)
        return self._csv_bytes(self.list(video_id))

    @staticmethod
    def _csv_bytes(records):
        output = io.StringIO(newline="")
        writer = csv.DictWriter(output, fieldnames=CSV_FIELDS, lineterminator="\r\n")
        writer.writeheader()
        for record in records:
            writer.writerow({key: _csv_text(record[key]) for key in CSV_FIELDS})
        return output.getvalue().encode("utf-8-sig")

    @staticmethod
    def _csv_filename(video_id, name):
        stem = unicodedata.normalize("NFKD", Path(name).stem).encode("ascii", "ignore").decode()
        stem = re.sub(r"[^A-Za-z0-9_-]+", "_", stem).strip("_-")[:50] or "video"
        identity = video_id if re.fullmatch(r"[A-Za-z0-9_-]{1,64}", video_id) else hashlib.sha256(video_id.encode()).hexdigest()
        return f"{stem}_{identity}.csv"

    @classmethod
    def _queue_csv(cls, connection, video_id, name):
        connection.execute(
            "INSERT INTO annotation_csv_exports (video_id, video_name, csv_filename, pending) "
            "VALUES (?, ?, ?, 1) ON CONFLICT(video_id) DO UPDATE SET "
            "video_name = excluded.video_name, pending = 1, last_error = NULL",
            (video_id, name, cls._csv_filename(video_id, name)),
        )

    def _csv_path(self, filename):
        if Path(filename).name != filename or not filename.endswith(".csv"):
            raise ValueError("CSV dosya adı geçersiz.")
        return self.db_path.parent / "annotations_csv" / filename

    @staticmethod
    def _write_csv(path, payload):
        path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary = tempfile.mkstemp(prefix="." + path.name + ".", suffix=".tmp", dir=path.parent)
        temporary = Path(temporary)
        try:
            with os.fdopen(descriptor, "wb") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)

    def csv_status(self, video_id):
        """Read snapshot state without creating files or changing annotations."""
        video_id = _text(video_id, "Video kimliği", 256)
        result = {"video_id": video_id, "state": "not_created", "filename": None,
                  "path": None, "last_exported_at": None, "error": None}
        with self._connection() as connection:
            row = connection.execute("SELECT * FROM annotation_csv_exports WHERE video_id = ?", (video_id,)).fetchone()
        if row is None:
            return result
        path = self._csv_path(row["csv_filename"])
        result.update(filename=row["csv_filename"], path=str(path), last_exported_at=row["exported_at"], error=row["last_error"])
        result["state"] = "error" if row["last_error"] else "pending" if row["pending"] else "up_to_date" if path.is_file() else "not_created"
        return result

    def _refresh_csv(self, video_ids):
        """CSV is a derivative: its failure must not turn a committed save into an error."""
        files, errors = [], []
        for video_id in dict.fromkeys(video_ids):
            try:
                with _CSV_LOCK:
                    # This writer transaction also serializes separate app processes:
                    # no mutation/newer export can race with this snapshot publication.
                    with self._connection(write=True) as connection:
                        row = connection.execute("SELECT * FROM annotation_csv_exports WHERE video_id = ?", (video_id,)).fetchone()
                        if row is None:
                            raise AnnotationNotFound("Bu video için CSV kaydı bulunamadı.")
                        try:
                            self._write_csv(self._csv_path(row["csv_filename"]), self._csv_bytes(self._active_rows(connection, video_id)))
                        except (OSError, UnicodeError, csv.Error):
                            message = "Anotasyon veritabanına kaydedildi; CSV güncellenemedi. Klasörün yazma iznini kontrol edip yeniden deneyin."
                            connection.execute("UPDATE annotation_csv_exports SET pending = 1, last_error = ? WHERE video_id = ?", (message, video_id))
                        else:
                            connection.execute("UPDATE annotation_csv_exports SET pending = 0, exported_at = ?, last_error = NULL WHERE video_id = ?", (_now(), video_id))
                    status = self.csv_status(video_id)
                files.append(status)
                if status["state"] != "up_to_date":
                    errors.append({"video_id": video_id, "message": status["error"] or "CSV henüz güncel değil; yeniden deneyin."})
            except (sqlite3.Error, OSError, ValueError, KeyError):
                message = "Veritabanı kaydedildi; CSV oluşturulamadı veya durumu okunamadı. Yeniden deneyin."
                errors.append({"video_id": video_id, "message": message})
        self.last_export_status = {"ok": not errors, "files": files, "errors": errors}
        return self.last_export_status

    def sync_exports(self, video_ids=None):
        """Explicit backfill/retry, also suitable for application startup.

        Existing times, labels and annotation revisions remain unchanged. Videos
        with no active annotations get a valid header-only CSV.
        """
        if video_ids is not None:
            if not isinstance(video_ids, (list, tuple)):
                raise ValueError("Video kimlikleri liste olmalı.")
            video_ids = list(dict.fromkeys(_text(value, "Video kimliği", 256) for value in video_ids))
        with self._connection(write=True) as connection:
            names = {row["video_id"]: row["video_name"] for row in connection.execute(
                "SELECT video_id, MIN(video_name) AS video_name FROM annotations GROUP BY video_id")}
            names.update({row["video_id"]: row["video_name"] for row in connection.execute("SELECT video_id, video_name FROM annotation_csv_exports")})
            for row in connection.execute("SELECT video_id, metadata_json FROM video_sources"):
                metadata = json.loads(row["metadata_json"])
                names[row["video_id"]] = _text(metadata.get("name"), "Video adı", 512)
            targets = sorted(names) if video_ids is None else video_ids
            for video_id in targets:
                if video_id not in names:
                    raise AnnotationNotFound("CSV için kayıtlı bir video gerekli.")
                self._queue_csv(connection, video_id, names[video_id])
        return self._refresh_csv(targets)
