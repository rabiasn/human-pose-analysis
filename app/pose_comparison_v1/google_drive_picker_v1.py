"""Private Drive video selection through Google's native Picker and OAuth/PKCE.

Only standard-library networking is used. OAuth tokens/codes remain in memory.
A distributed application can supply its publisher-owned Desktop OAuth client
configuration; users then only select their Google account and files. No model
is run here. The caller validates videos and registers imported files.

Picker protocol: https://developers.google.com/workspace/drive/picker/guides/desktop-mobile-picker
"""
from __future__ import annotations

import base64
import copy
import hashlib
import json
import os
import re
import secrets
import threading
import time
import unicodedata
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, quote, urlencode, urlparse
from urllib.request import HTTPRedirectHandler, Request, build_opener

from video_import_v1 import import_video_source, VideoImportError, VideoImportCancelled

AUTH_URL = 'https://accounts.google.com/o/oauth2/v2/auth'
TOKEN_URL = 'https://oauth2.googleapis.com/token'
API_ROOT = 'https://www.googleapis.com/drive/v3/files/'
SCOPE = 'https://www.googleapis.com/auth/drive.file'
CALLBACK_PATH = '/api/drive/callback'
VIDEO_MIMES = ','.join(('video/mp4', 'video/quicktime', 'video/x-msvideo',
                        'video/x-matroska', 'video/webm', 'video/mpeg',
                        'video/mp2t', 'video/x-m4v', 'application/zip', 'application/x-zip-compressed'))
MAX_JSON = 1024 * 1024
MAX_GET_RETRIES = 3
ID_RE = re.compile(r'[A-Za-z0-9_-]{1,200}\Z')


class DriveConflict(ValueError):
    """Another Drive selection/import is active."""


class _Cancelled(Exception):
    pass


class _DriveError(Exception):
    def __init__(self, message, *, stop=False):
        super().__init__(message)
        self.stop = stop


def _https_url(url, *, content=False):
    try:
        p = urlparse(url)
        invalid = p.scheme != 'https' or p.username or p.password or p.port not in (None, 443) or p.fragment
    except ValueError:
        return False
    if invalid:
        return False
    if p.hostname == 'www.googleapis.com' and p.path.startswith('/drive/v3/files/'):
        return True
    if content and p.hostname and (p.hostname == 'content.googleapis.com' or p.hostname.endswith('.googleusercontent.com')):
        return True
    return False


class _SafeRedirect(HTTPRedirectHandler):
    """Only downloaded content may redirect; never forward a bearer to a CDN."""
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not getattr(req, '_drive_content', False) or not _https_url(newurl, content=True):
            raise _DriveError('Google Drive beklenmeyen bir adrese yönlendirdi; aktarım durduruldu.')
        redirected = super().redirect_request(req, fp, code, msg, headers, newurl)
        if redirected is None:
            raise _DriveError('Google Drive indirme yönlendirmesi tamamlanamadı.')
        redirected.remove_header('Authorization')
        redirected._drive_content = True
        return redirected


def _credential(value):
    if not isinstance(value, dict) or not isinstance(value.get('installed'), dict) or 'web' in value:
        raise ValueError('Google Cloud’dan Masaüstü uygulaması için indirilen OAuth JSON dosyasını seçin.')
    inner = value['installed']
    client_id, secret = inner.get('client_id'), inner.get('client_secret')
    if not isinstance(client_id, str) or not re.fullmatch(r'[A-Za-z0-9._-]+\.apps\.googleusercontent\.com', client_id):
        raise ValueError('OAuth dosyasında geçerli Google uygulama kimliği bulunamadı.')
    if not isinstance(secret, str) or not 1 <= len(secret) <= 4096 or any(ord(c) < 32 for c in secret):
        raise ValueError('OAuth dosyasında geçerli uygulama anahtarı bulunamadı.')
    # All remote endpoints are fixed constants, not values supplied in this JSON.
    return {'installed': {'client_id': client_id, 'client_secret': secret}}


def _read_credential(path):
    with Path(path).open('rb') as handle:
        raw = handle.read(65537)
    if len(raw) > 65536:
        raise ValueError('OAuth dosyası beklenen boyutu aşıyor.')
    return _credential(json.loads(raw))


def _one(query, key, *, optional=False):
    value = query.get(key)
    if isinstance(value, list):
        if len(value) != 1:
            raise ValueError('Google dönüş bilgileri geçersiz.')
        value = value[0]
    if optional and value is None:
        return None
    if not isinstance(value, str) or not value or len(value) > 16384 or any(ord(c) < 32 for c in value):
        raise ValueError('Google dönüş bilgileri eksik veya geçersiz.')
    return value


def _origin(value):
    if not isinstance(value, str):
        raise ValueError('Geçerli yerel uygulama adresi gerekli.')
    try:
        p = urlparse(value)
        if (p.scheme != 'http' or p.hostname not in ('127.0.0.1', 'localhost') or p.username or p.password
                or p.path not in ('', '/') or p.query or p.fragment or not p.port or not 1 <= p.port <= 65535):
            raise ValueError
    except ValueError:
        raise ValueError('Google dönüş adresi yalnızca bu bilgisayardaki uygulama olabilir.') from None
    return f'http://{p.hostname}:{p.port}'


def _filename(name, allowed):
    if (not isinstance(name, str) or not name or len(name.encode('utf-8', errors='replace')) > 240
            or name in ('.', '..') or '/' in name or '\\' in name
            or any(unicodedata.category(c) in ('Cc', 'Cs') for c in name)):
        raise _DriveError('Drive dosyasının adı yerel kayda uygun değil.')
    if Path(name).suffix.lower() not in allowed:
        raise _DriveError('Seçilen dosya desteklenen bir video veya ZIP biçiminde değil.')
    return name


class DrivePickerService:
    def __init__(self, data_dir, on_video, inspect_video, allowed_extensions,
                 max_bytes=4 * 1024 ** 3, opener=None, clock=None, application_config=None):
        self.data_dir = Path(data_dir)
        self.config_path = self.data_dir / 'google_drive' / 'client.json'
        self.application_config_path = Path(application_config) if application_config is not None else None
        self._publisher_mode = application_config is not None
        self._configuration_source = 'missing'
        self.on_video, self.inspect_video = on_video, inspect_video
        self.allowed_extensions = frozenset(str(ext).lower() for ext in allowed_extensions)
        self.max_bytes = int(max_bytes)
        self.opener = opener or build_opener(_SafeRedirect())
        self.clock = clock or time.monotonic
        self._lock = threading.RLock()
        self._client = None
        self._pending = None
        self._worker = None
        self._cancel = threading.Event()
        self._state = self._empty()
        if self._publisher_mode:
            try:
                self._client = _read_credential(self.application_config_path)
                self._configuration_source = 'publisher'
                self._state['message'] = 'Google hesabınızı ve eklenecek dosyaları seçebilirsiniz.'
            except FileNotFoundError:
                self._state['message'] = 'Bu sürümün Google Drive bağlantısı yayıncı tarafından henüz yapılandırılmamış.'
            except (OSError, ValueError, TypeError):
                self._configuration_source = 'invalid_publisher'
                self._state.update(status='error', message='Bu sürümün Google Drive uygulama ayarı geçersiz. Yayıncıyla iletişime geçin.')
        elif self.config_path.is_file():
            try:
                self._client = _read_credential(self.config_path)
                self._configuration_source = 'local'
            except (OSError, ValueError, TypeError):
                self._state['message'] = 'Google Drive uygulama ayarı okunamadı; OAuth dosyasını yeniden seçin.'

    @staticmethod
    def _empty():
        return dict(status='idle', session_id=None, current_name='', completed_files=0,
                    processed_files=0, total_files=0, imported_video_count=0, bytes_downloaded=0, bytes_total=None,
                    imported=[], errors=[], message='Drive’dan video seçebilirsiniz.')

    def _active(self):
        return (self._worker is not None and self._worker.is_alive()) or (
            self._pending is not None and self.clock() <= self._pending['expires'])

    def configure(self, credential_dict):
        if self._publisher_mode:
            raise DriveConflict('Google Drive uygulama ayarı yayıncı tarafından yönetiliyor; kullanıcı kurulumu gerekmiyor.')
        cleaned = _credential(credential_dict)
        with self._lock:
            if self._active():
                raise DriveConflict('Drive seçimi veya aktarımı sürerken bağlantı ayarı değiştirilemez.')
            directory = self.config_path.parent
            directory.mkdir(parents=True, exist_ok=True, mode=0o700)
            temporary = directory / ('.client-' + secrets.token_hex(8) + '.json')
            try:
                fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                with os.fdopen(fd, 'w', encoding='utf-8') as handle:
                    json.dump(cleaned, handle)
                    handle.flush()
                    os.fsync(handle.fileno())
                temporary.replace(self.config_path)
                os.chmod(self.config_path, 0o600)
            finally:
                temporary.unlink(missing_ok=True)
            self._client = cleaned
            self._configuration_source = 'local'
            self._pending = None
            self._state = self._empty()
            self._state['message'] = 'Uygulama ayarı kaydedildi. Google Drive’dan video seçebilirsiniz.'
        return self.status()

    def status(self):
        with self._lock:
            if self._pending is not None and self.clock() > self._pending['expires']:
                self._pending = None
                self._state.update(status='error', message='Google seçiminin süresi doldu; Drive’dan tekrar seçin.')
            state = copy.deepcopy(self._state)
            state['configured'] = self._client is not None
            state['configuration_source'] = self._configuration_source
            return state

    def start(self, origin):
        origin = _origin(origin)
        with self._lock:
            if self._client is None:
                if self._publisher_mode:
                    raise ValueError('Bu sürümün Google Drive bağlantısı yayıncı tarafından yapılandırılmalı. Kullanıcı hesabınızda ek kurulum gerekmez.')
                raise ValueError('Önce Google Drive bağlantısının ilk kurulumunu tamamlayın.')
            if self._active():
                raise DriveConflict('Bir Drive seçimi veya aktarımı zaten sürüyor.')
            nonce, verifier, identity = secrets.token_urlsafe(32), secrets.token_urlsafe(48), secrets.token_hex(12)
            challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode('ascii')).digest()).decode('ascii').rstrip('=')
            redirect = origin + CALLBACK_PATH
            self._cancel = threading.Event()
            self._state = self._empty()
            self._state.update(status='awaiting_authorization', session_id=identity,
                               message='Tarayıcıda Google hesabınızı ve eklenecek videoları seçin.')
            self._pending = dict(state=nonce, verifier=verifier, redirect_uri=redirect,
                                 expires=self.clock() + 600, session_id=identity)
            params = dict(client_id=self._client['installed']['client_id'], scope=SCOPE,
                          redirect_uri=redirect, response_type='code', access_type='online',
                          prompt='consent select_account', trigger_onepick='true', allow_multiple='true',
                          mimetypes=VIDEO_MIMES, state=nonce, code_challenge=challenge,
                          code_challenge_method='S256')
            return {'authorization_url': AUTH_URL + '?' + urlencode(params), 'session_id': identity}

    def accept_callback(self, query):
        if not isinstance(query, dict):
            raise ValueError('Google dönüş bilgileri geçersiz.')
        supplied_state = _one(query, 'state')
        with self._lock:
            pending = self._pending
            if pending is None or self.clock() > pending['expires']:
                raise ValueError('Google seçimi bulunamadı veya süresi doldu; yeniden başlatın.')
            if not secrets.compare_digest(supplied_state, pending['state']):
                raise ValueError('Google dönüşü bu uygulamanın başlattığı seçimle eşleşmiyor.')
            error = _one(query, 'error', optional=True)
            if error:
                self._pending = None
                self._state.update(status='cancelled', message='Google hesabı veya dosya seçimi tamamlanmadı.')
                return self.status()
            code = _one(query, 'code')
            picked = _one(query, 'picked_file_ids')
            file_ids = list(dict.fromkeys(part.strip() for part in picked.split(',')))
            if not 1 <= len(file_ids) <= 200 or any(not ID_RE.fullmatch(item) for item in file_ids):
                raise ValueError('Google seçimi geçerli video dosyaları içermiyor.')
            self._pending = None  # A valid callback can only be consumed once.
            self._state.update(status='downloading', total_files=len(file_ids), message='Google bağlantısı doğrulanıyor.')
            client = dict(self._client['installed'])
            cancel = self._cancel
            self._worker = threading.Thread(target=self._import, args=(pending, code, client, file_ids, cancel), daemon=True)
            self._worker.start()
            return self.status()

    def cancel(self):
        with self._lock:
            self._cancel.set()
            self._pending = None
            if self._state['status'] in ('awaiting_authorization', 'downloading'):
                self._state.update(status='cancelled', message='Aktarım durduruldu; tamamlanan videolar korunuyor.')
            return self.status()

    def close(self):
        self.cancel()

    def _set(self, identity, **fields):
        with self._lock:
            if self._state['session_id'] == identity:
                self._state.update(fields)

    @staticmethod
    def _check_cancel(cancel):
        if cancel.is_set():
            raise _Cancelled

    @staticmethod
    def _error_reasons(response):
        """Read only reason codes, never surface Google's raw error/account data."""
        try:
            raw = response.read(65537)
            if len(raw) > 65536:
                return set()
            error = json.loads(raw).get('error', {})
            if not isinstance(error, dict):
                return set()
            return {item['reason'] for item in error.get('errors', [])
                    if isinstance(item, dict) and isinstance(item.get('reason'), str)}
        except (ValueError, TypeError, AttributeError, OSError):
            return set()

    @staticmethod
    def _retry_delay(attempt, headers=None):
        # Google's truncated exponential backoff; a numeric Retry-After may
        # extend the wait, with a bound so the local cancel action stays useful.
        delay = 2 ** attempt + secrets.randbelow(1000) / 1000
        try:
            value = float((headers or {}).get('Retry-After', 0))
            if 0 <= value <= 30:
                delay = max(delay, value)
        except (ValueError, TypeError, OverflowError):
            pass
        return min(delay, 30)

    def _wait_for_retry(self, attempt, cancel, headers=None):
        if cancel.wait(self._retry_delay(attempt, headers)):
            raise _Cancelled

    def _open(self, request, *, content=False, cancel=None):
        url = request.full_url
        if url != TOKEN_URL and not _https_url(url):
            raise _DriveError('Drive isteği beklenen Google adresine ait değil.')
        request._drive_content = content
        cancel = cancel if cancel is not None else self._cancel
        # Authorization codes are single-use. Only safe GETs may be replayed;
        # already received video bytes are never appended/reused on a failure.
        retries = MAX_GET_RETRIES if request.get_method() == 'GET' else 0
        for attempt in range(retries + 1):
            self._check_cancel(cancel)
            try:
                response = self.opener.open(request, timeout=30)
                break
            except HTTPError as exc:
                reasons = self._error_reasons(exc)
                code, headers = exc.code, exc.headers
                exc.close()
                rate_limited = code == 429 or (code == 403 and bool(
                    reasons & {'rateLimitExceeded', 'userRateLimitExceeded'}))
                if (rate_limited or code in (500, 502, 503, 504)) and attempt < retries:
                    self._wait_for_retry(attempt, cancel, headers)
                    continue
                if code == 401:
                    raise _DriveError('Google oturumu sona erdi; Drive’dan tekrar dosya seçin.', stop=True) from None
                if url == TOKEN_URL:
                    raise _DriveError('Google yetkilendirmesi tamamlanamadı; OAuth uygulama ayarlarını kontrol edin.', stop=True) from None
                if code == 403 and reasons & {'accessNotConfigured', 'serviceDisabled'}:
                    raise _DriveError('Google Drive API bu uygulamanın Google Cloud projesinde etkin değil. Yayıncı uygulama ayarını tamamlamalı.', stop=True) from None
                if rate_limited:
                    raise _DriveError('Google Drive aktarım sınırına ulaşıldı; tekrar denemelere rağmen yanıt alınamadı. Daha sonra tekrar seçin.', stop=True) from None
                if code in (403, 404):
                    raise _DriveError('Seçilen Drive dosyasına erişilemiyor. Doğru hesabı seçtiğinizi ve dosyanın indirme iznini kontrol edin.') from None
                raise _DriveError('Google Drive indirmeyi tamamlayamadı; dosyayı tekrar seçin.') from None
            except (URLError, TimeoutError, OSError):
                if attempt < retries:
                    self._wait_for_retry(attempt, cancel)
                    continue
                raise _DriveError('Google Drive bağlantısı kurulamadı veya zaman aşımına uğradı. Dosyayı tekrar seçin.') from None
        final_url = response.geturl() if hasattr(response, 'geturl') else url
        valid = final_url == TOKEN_URL if url == TOKEN_URL else _https_url(final_url, content=content)
        if not valid:
            response.close()
            raise _DriveError('Google Drive beklenmeyen bir adrese yönlendirdi; aktarım durduruldu.')
        return response

    def _json(self, request, *, cancel=None):
        with self._open(request, cancel=cancel) as response:
            raw = response.read(MAX_JSON + 1)
        if len(raw) > MAX_JSON:
            raise _DriveError('Google yanıtı beklenen boyutu aşıyor.')
        try:
            value = json.loads(raw)
            if not isinstance(value, dict):
                raise ValueError
            return value
        except (ValueError, UnicodeError):
            raise _DriveError('Google yanıtı okunamadı; tekrar deneyin.') from None

    def _exchange(self, pending, code, client):
        form = dict(code=code, client_id=client['client_id'], client_secret=client['client_secret'],
                    redirect_uri=pending['redirect_uri'], grant_type='authorization_code',
                    code_verifier=pending['verifier'])
        payload = self._json(Request(TOKEN_URL, data=urlencode(form).encode('ascii'),
                                     headers={'Content-Type': 'application/x-www-form-urlencoded'}, method='POST'))
        token = payload.get('access_token')
        if not isinstance(token, str) or not 1 <= len(token) <= 16384 or any(ord(c) < 32 for c in token):
            raise _DriveError('Google erişim izni alınamadı; yeniden dosya seçin.', stop=True)
        if payload.get('token_type', 'Bearer').lower() != 'bearer':
            raise _DriveError('Google erişim izni beklenen biçimde değil.', stop=True)
        return token

    def _download(self, identity, file_id, token, cancel):
        self._check_cancel(cancel)
        endpoint = API_ROOT + quote(file_id, safe='')
        headers = {'Authorization': 'Bearer ' + token}
        fields = 'id,name,mimeType,size,capabilities(canDownload),trashed'
        metadata = self._json(Request(endpoint + '?' + urlencode({'fields': fields, 'supportsAllDrives': 'true'}), headers=headers), cancel=cancel)
        if metadata.get('id', file_id) != file_id:
            raise _DriveError('Google dosya kimliği seçilen dosyayla eşleşmiyor.')
        name = _filename(metadata.get('name'), self.allowed_extensions | {'.zip'})
        is_zip = Path(name).suffix.lower() == '.zip'
        mime = metadata.get('mimeType', '')
        if not isinstance(mime, str) or not (mime in ('application/zip', 'application/x-zip-compressed', 'application/octet-stream') if is_zip else mime.startswith('video/') or mime == 'application/octet-stream'):
            raise _DriveError('Seçilen Drive dosyası bir video veya ZIP değil.')
        capabilities = metadata.get('capabilities', {})
        if not isinstance(capabilities, dict):
            raise _DriveError('Drive dosyasının indirme yetkisi okunamadı.')
        if metadata.get('trashed') or capabilities.get('canDownload') is False:
            raise _DriveError('Bu Drive dosyası indirilemiyor veya çöp kutusunda.')
        declared = metadata.get('size')
        try:
            if isinstance(declared, bool):
                raise ValueError
            declared = int(declared) if declared is not None else None
        except (ValueError, TypeError, OverflowError):
            raise _DriveError('Drive dosyasının boyutu okunamadı.') from None
        if declared is not None and not 0 < declared <= self.max_bytes:
            raise _DriveError('Video boş veya 4 GB indirme sınırını aşıyor.')
        self._set(identity, current_name=name, bytes_downloaded=0, bytes_total=declared,
                  message='Seçilen video Drive’dan indiriliyor.')
        directory = self.data_dir / 'drive_imports' / identity / file_id
        directory.mkdir(parents=True, exist_ok=False)
        final, partial = directory / name, directory / (name + '.part')
        written, published = 0, False
        try:
            with self._open(Request(endpoint + '?alt=media&supportsAllDrives=true', headers=headers), content=True, cancel=cancel) as response:
                length = response.headers.get('Content-Length')
                try:
                    length = int(length) if length is not None else None
                except (ValueError, TypeError):
                    raise _DriveError('Drive indirme boyutu geçersiz.') from None
                if length is not None and not 0 < length <= self.max_bytes:
                    raise _DriveError('Video boş veya 4 GB indirme sınırını aşıyor.')
                self._set(identity, bytes_total=length if length is not None else declared)
                with partial.open('xb') as sink:
                    while True:
                        self._check_cancel(cancel)
                        chunk = response.read(1024 * 1024)
                        if not chunk:
                            break
                        written += len(chunk)
                        if written > self.max_bytes:
                            raise _DriveError('Video 4 GB indirme sınırını aşıyor.')
                        sink.write(chunk)
                        self._set(identity, bytes_downloaded=written)
                    sink.flush()
                    os.fsync(sink.fileno())
                if written == 0 or (length is not None and written != length) or (declared is not None and written != declared):
                    raise _DriveError('Video aktarımı eksik kaldı; dosya video listesine eklenmedi.')
            self._check_cancel(cancel)
            partial.replace(final)
            if is_zip:
                self._set(identity, message='ZIP açılıyor; içindeki videolar kontrol ediliyor.')
                try:
                    batch = import_video_source(final, directory / 'videos', self.inspect_video,
                                                self.allowed_extensions, cancel)
                except VideoImportCancelled:
                    raise _Cancelled from None
                except VideoImportError as exc:
                    raise _DriveError(str(exc)) from None
                registered_videos, errors, retained = [], list(batch['errors']), set()
                try:
                    for video in batch['videos']:
                        self._check_cancel(cancel)
                        try:
                            registered = self.on_video(video)
                        except Exception:
                            errors.append(f"{video['name']}: Video indirildi ancak uygulama listesine kaydedilemedi; yeniden deneyin.")
                            continue
                        retained.add(str(Path(video['path'])))
                        registered = registered if isinstance(registered, dict) else video
                        registered_videos.append({'video_id': str(registered.get('video_id', video['video_id'])),
                                                  'name': str(video.get('name') or Path(video['path']).name)})
                    return {'videos': registered_videos, 'errors': errors}
                except _Cancelled:
                    # The caller must still learn about videos already registered.
                    if registered_videos:
                        return {'videos': registered_videos, 'errors': errors}
                    raise
                finally:
                    for video in batch['videos']:
                        video_path = Path(video['path'])
                        if str(video_path) not in retained:
                            video_path.unlink(missing_ok=True)
            try:
                video = self.inspect_video(final)
                if not isinstance(video, dict) or not video.get('video_id'):
                    raise ValueError
            except Exception:
                raise _DriveError('İndirilen dosya geçerli bir video olarak okunamadı.') from None
            self._check_cancel(cancel)
            try:
                registered = self.on_video(video)
            except Exception:
                raise _DriveError('Video indirildi ancak uygulama listesine kaydedilemedi; yeniden deneyin.') from None
            published = True
            registered = registered if isinstance(registered, dict) else video
            return {'videos': [{'video_id': str(registered.get('video_id', video['video_id'])), 'name': name}], 'errors': []}
        finally:
            partial.unlink(missing_ok=True)
            # A ZIP is transport only; its registered videos live in /videos.
            if not published:
                final.unlink(missing_ok=True)

    def _import(self, pending, code, client, file_ids, cancel):
        identity = pending['session_id']
        imported, errors, processed, completed = [], [], 0, 0
        cancelled = False
        token = None
        try:
            self._check_cancel(cancel)
            token = self._exchange(pending, code, client)
            code = None
            for file_id in file_ids:
                self._check_cancel(cancel)
                self._set(identity, bytes_downloaded=0, bytes_total=None, current_name='', message='Drive dosya bilgileri alınıyor.')
                try:
                    batch = self._download(identity, file_id, token, cancel)
                    imported.extend(batch['videos'])
                    errors.extend(batch['errors'])
                    completed += bool(batch['videos'])
                except _DriveError as exc:
                    errors.append(str(exc))
                    if exc.stop:
                        processed += 1
                        break
                processed += 1
                self._set(identity, imported=copy.deepcopy(imported), completed_files=completed, imported_video_count=len(imported),
                          processed_files=processed, errors=list(errors))
        except _Cancelled:
            cancelled = True
        except _DriveError as exc:
            errors.append(str(exc))
        except Exception:
            errors.append('Drive aktarımı tamamlanamadı; seçimi yeniden deneyin.')
        finally:
            token = None
            code = None
            cancelled = cancelled or cancel.is_set()
            status = 'cancelled' if cancelled else 'partial' if imported and errors else 'error' if errors else 'completed'
            message = ('Aktarım durduruldu; tamamlanan videolar korunuyor.' if cancelled else
                       f'{len(imported)} video eklendi.' if not errors else
                       f'{len(imported)} video eklendi; bazı dosyalar eklenemedi.' if imported else
                       'Drive videoları eklenemedi; hata ayrıntısını kontrol edin.')
            self._set(identity, status=status, message=message, imported=imported,
                      completed_files=completed, imported_video_count=len(imported), processed_files=processed, errors=errors)
