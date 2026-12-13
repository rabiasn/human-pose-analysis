"""Decode local videos, or safely unpack videos from one ZIP, without inference.

The caller owns source uploads and registration. Files returned from a ZIP are
owned by this helper until it returns; cancellation removes unpublished output.
Archive names never choose filesystem directories: each video gets an indexed
folder inside a newly created output directory.
"""
from __future__ import annotations

import shutil
import stat
import unicodedata
import zipfile
from pathlib import Path, PurePosixPath

MAX_VIDEO_BYTES = 4 * 1024 ** 3
MAX_TOTAL_BYTES = 8 * 1024 ** 3
MAX_VIDEOS = 200
MAX_ENTRIES = 2000
CHUNK_BYTES = 1024 * 1024


class VideoImportError(ValueError):
    """A source is unsupported or an archive must not be extracted."""


class VideoImportCancelled(Exception):
    """The caller cancelled before any extracted videos were published."""


def _cancelled(event):
    if event is not None and event.is_set():
        raise VideoImportCancelled('Video aktarımı durduruldu.')


def _archive_entry(info):
    name = getattr(info, 'orig_filename', info.filename)
    if (not name or len(name) > 4096 or '\\' in name or ':' in name or
            any(unicodedata.category(c) in ('Cc', 'Cs') for c in name)):
        raise VideoImportError('ZIP dosyasında güvenli olmayan bir dosya yolu var.')
    path = PurePosixPath(name)
    if path.is_absolute() or '..' in path.parts or not path.parts:
        raise VideoImportError('ZIP dosyasında güvenli olmayan bir dosya yolu var.')
    mode = stat.S_IFMT(info.external_attr >> 16)
    if mode not in (0, stat.S_IFREG, stat.S_IFDIR) or stat.S_ISLNK(info.external_attr >> 16):
        raise VideoImportError('ZIP içindeki bağlantı ve özel dosyalar desteklenmiyor.')
    if info.flag_bits & 1:
        raise VideoImportError('Şifreli ZIP dosyaları desteklenmiyor.')
    if info.file_size < 0 or info.compress_size < 0:
        raise VideoImportError('ZIP dosyasının boyut bilgileri geçersiz.')
    if len(path.name.encode('utf-8', errors='replace')) > 240:
        raise VideoImportError('ZIP içindeki dosya adı çok uzun.')
    return path


def _inspect(path, inspect_video):
    video = inspect_video(path)
    if not isinstance(video, dict) or not video.get('video_id'):
        raise ValueError('Video bilgileri okunamadı.')
    return video


def import_video_source(path, output_dir, inspect_video, allowed_extensions, cancel_event=None,
                        *, max_video_bytes=None, max_total_bytes=None, max_videos=None, max_entries=None):
    """Return ``{videos: [...], errors: [...]}`` for one video or ZIP source.

    Invalid individual videos are skipped with safe errors; unsupported or
    unsafe archives raise VideoImportError before output is created. Nested
    directories are supported, nested ZIPs and non-video entries are ignored.
    No model, database registration, external process or package is used.
    """
    path, output = Path(path), Path(output_dir)
    allowed = frozenset(str(ext).lower() for ext in allowed_extensions)
    max_video_bytes = MAX_VIDEO_BYTES if max_video_bytes is None else int(max_video_bytes)
    max_total_bytes = MAX_TOTAL_BYTES if max_total_bytes is None else int(max_total_bytes)
    max_videos = MAX_VIDEOS if max_videos is None else int(max_videos)
    max_entries = MAX_ENTRIES if max_entries is None else int(max_entries)
    _cancelled(cancel_event)
    if not path.is_file():
        raise VideoImportError('Aktarılacak dosya bulunamadı.')
    if path.suffix.lower() != '.zip':
        if path.suffix.lower() not in allowed:
            raise VideoImportError('Bir video veya ZIP dosyası seçin.')
        if not 0 < path.stat().st_size <= max_video_bytes:
            raise VideoImportError('Video boş veya 4 GB sınırından büyük.')
        try:
            video = _inspect(path, inspect_video)
        except Exception:
            return {'videos': [], 'errors': [f'{path.name}: Geçerli bir video olarak okunamadı.']}
        _cancelled(cancel_event)
        return {'videos': [video], 'errors': []}
    try:
        archive = zipfile.ZipFile(path)
    except (OSError, zipfile.BadZipFile, zipfile.LargeZipFile):
        raise VideoImportError('ZIP dosyası açılamadı; dosya eksik veya bozuk olabilir.') from None
    videos, errors, total_written = [], [], 0
    created = False
    with archive:
        infos = archive.infolist()
        if len(infos) > max_entries:
            raise VideoImportError('ZIP dosyasında çok fazla dosya var (en fazla 2000).')
        candidates = []
        for index, info in enumerate(infos):
            _cancelled(cancel_event)
            member = _archive_entry(info)
            if info.is_dir() or member.parts[0] == '__MACOSX' or member.name == '.DS_Store' or member.name.startswith('._'):
                continue
            if member.suffix.lower() not in allowed:
                continue
            candidates.append((index, info, member.name))
        if not candidates:
            raise VideoImportError('ZIP dosyasında desteklenen video bulunamadı.')
        if len(candidates) > max_videos:
            raise VideoImportError('Bir ZIP dosyasından en fazla 200 video eklenebilir.')
        if any(info.file_size > max_video_bytes for _, info, _ in candidates):
            raise VideoImportError('ZIP içindeki bir video 4 GB sınırından büyük.')
        if sum(info.file_size for _, info, _ in candidates) > max_total_bytes:
            raise VideoImportError('ZIP içindeki videoların toplamı 8 GB sınırını aşıyor.')
        # No archive-controlled path is used, and existing output is never reused.
        try:
            output.mkdir(parents=True, exist_ok=False)
            created = True
            for index, info, name in candidates:
                _cancelled(cancel_event)
                directory = output / f'{index:04d}'
                directory.mkdir()
                final, partial = directory / name, directory / (name + '.part')
                written = 0
                try:
                    with archive.open(info) as source, partial.open('xb') as sink:
                        while True:
                            _cancelled(cancel_event)
                            chunk = source.read(CHUNK_BYTES)
                            if not chunk:
                                break
                            written += len(chunk)
                            total_written += len(chunk)
                            if written > max_video_bytes or total_written > max_total_bytes:
                                raise VideoImportError('ZIP açılırken video boyutu sınırı aşıldı.')
                            sink.write(chunk)
                    if written != info.file_size or written == 0:
                        raise ValueError('Eksik veya boş video')
                    partial.replace(final)
                    video = _inspect(final, inspect_video)
                    _cancelled(cancel_event)
                except (VideoImportCancelled, VideoImportError):
                    raise
                except Exception:
                    errors.append(f'{name}: ZIP içindeki video okunamadı veya dosya bozuk.')
                    final.unlink(missing_ok=True)
                else:
                    videos.append(video)
                finally:
                    partial.unlink(missing_ok=True)
            _cancelled(cancel_event)
        except BaseException:
            if created:
                shutil.rmtree(output)
            raise
    if not videos:
        shutil.rmtree(output)
    return {'videos': videos, 'errors': errors}
