"""Mocked OAuth and video-download tests. No Google login/network/model runs."""
import base64
import hashlib
import importlib.util
import io
import json
import os
import tempfile
import sys
import zipfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, urlparse
from urllib.request import Request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'app/pose_comparison_v1'))
spec = importlib.util.spec_from_file_location('drive_picker_checks', ROOT/'app/pose_comparison_v1/google_drive_picker_v1.py')
drive = importlib.util.module_from_spec(spec); spec.loader.exec_module(drive)
CLIENT = {'installed': {'client_id': '123-unit-test.apps.googleusercontent.com', 'client_secret': 'GOCSPX-fake-client-secret'}}
TOKEN = 'fake-access-token-do-not-persist'


class Response(io.BytesIO):
    def __init__(self, body, url, headers=None):
        super().__init__(body)
        self.url, self.headers = url, headers or {}
    def geturl(self):
        return self.url


class FakeOpener:
    def __init__(self, files=None, token_error=None):
        self.files = files or {'file_one': {'name':'bebek_ş.mp4', 'body':b'VIDEO-test-content'}}
        self.requests = []
        self.token_error = token_error
    def open(self, request, timeout):
        self.requests.append(request)
        if request.full_url == drive.TOKEN_URL:
            if self.token_error:
                raise HTTPError(request.full_url,self.token_error,'fake error',{},io.BytesIO(b'secret response'))
            return Response(json.dumps({'access_token':TOKEN,'token_type':'Bearer','refresh_token':'not-saved'}).encode(),drive.TOKEN_URL)
        parsed = urlparse(request.full_url); identity = parsed.path.rsplit('/',1)[-1]
        item = self.files.get(identity)
        if item is None:
            raise HTTPError(request.full_url,404,'not found',{},None)
        if item.get('error'):
            raise HTTPError(request.full_url,item['error'],'fake',{},None)
        if parse_qs(parsed.query).get('alt') == ['media']:
            body=item['body']; headers={'Content-Length':str(item.get('content_length',len(body)))}
            return Response(body,item.get('final_url',request.full_url),headers)
        metadata=dict(id=identity,name=item['name'],mimeType=item.get('mime','video/mp4'),
                      size=item.get('size',len(item['body'])),capabilities=item.get('capabilities',{'canDownload':True}),
                      trashed=item.get('trashed',False))
        return Response(json.dumps(metadata).encode(),request.full_url)


class DrivePickerChecks(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(prefix='drive_picker_test_');self.addCleanup(self.temp.cleanup)
        self.path=Path(self.temp.name);self.files=[];self.now=[0.]
        self.opener=FakeOpener()
        self.service=self.make()
        self.service.configure(CLIENT)
    def make(self, opener=None, **kwargs):
        def inspect(path):
            if not path.read_bytes().startswith(b'VIDEO'):
                raise ValueError('invalid video')
            return {'video_id':'video-'+path.parent.name,'name':path.name,'path':str(path),'duration':1.}
        def register(video):
            self.files.append(video)
            return video
        return drive.DrivePickerService(self.path,register,inspect,{'.mp4','.mov'},opener=opener or self.opener,clock=lambda:self.now[0],**kwargs)
    def start(self, origin='http://127.0.0.1:8765'):
        return parse_qs(urlparse(self.service.start(origin)['authorization_url']).query)
    def finish(self, ids='file_one', **extra):
        query=self.start()
        result=self.service.accept_callback({'state':query['state'],'code':['fake-authorization-code'],'picked_file_ids':[ids],**extra})
        self.service._worker.join(timeout=5)
        self.assertFalse(self.service._worker.is_alive())
        return query,result,self.service.status()

    def test_configuration_is_local_private_and_survives_restart(self):
        self.assertTrue(self.make().status()['configured'])
        mode=os.stat(self.service.config_path).st_mode&0o777
        self.assertEqual(mode,0o600)
        stored=json.loads(self.service.config_path.read_text())
        self.assertEqual(stored,CLIENT)
        self.assertNotIn('secret',json.dumps(self.service.status()))
    def test_missing_or_wrong_client_configuration_has_clear_errors(self):
        empty=drive.DrivePickerService(self.path/'missing',lambda v:v,lambda p:{},{'.mp4'},opener=self.opener)
        self.assertFalse(empty.status()['configured'])
        with self.assertRaises(ValueError):empty.start('http://127.0.0.1:8765')
        for bad in ({},{'web':CLIENT['installed']},{'installed':{}},{'installed':{'client_id':'https://evil','client_secret':'x'}},
                    {'installed':{'client_id':CLIENT['installed']['client_id'],'client_secret':'a\nb'}}):
            with self.subTest(bad=bad),self.assertRaises(ValueError):self.service.configure(bad)
    def test_untrusted_credential_endpoints_are_not_retained(self):
        self.service.configure({'installed':{**CLIENT['installed'],'token_uri':'http://127.0.0.1:9999','auth_uri':'https://evil.invalid'}})
        self.assertEqual(json.loads(self.service.config_path.read_text()),CLIENT)
    def test_native_picker_scope_multi_and_pkce_are_specific(self):
        query=self.start()
        self.assertEqual(query['scope'],[drive.SCOPE]);self.assertEqual(query['trigger_onepick'],['true'])
        self.assertEqual(query['allow_multiple'],['true']);self.assertIn('video/mp4',query['mimetypes'][0])
        self.assertEqual(query['access_type'],['online']);self.assertEqual(query['code_challenge_method'],['S256'])
        self.assertEqual(query['redirect_uri'],['http://127.0.0.1:8765/api/drive/callback'])
        verifier=self.service._pending['verifier']
        expected=base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).decode().rstrip('=')
        self.assertEqual(query['code_challenge'],[expected])
        safe=json.dumps(self.service.status())
        self.assertNotIn(verifier,safe);self.assertNotIn(query['state'][0],safe)
    def test_only_local_loopback_origins_are_accepted(self):
        for origin in ['https://evil.invalid','http://127.0.0.1:8765/other','http://user@localhost:8765',
                       'http://127.0.0.1:8765?x=1','http://127.0.0.1','http://localhost:bad','https://localhost:8765']:
            with self.subTest(origin=origin),self.assertRaises(ValueError):self.service.start(origin)
        self.assertEqual(self.start('http://localhost:8765')['redirect_uri'],['http://localhost:8765/api/drive/callback'])
    def test_concurrent_selection_and_reconfiguration_are_rejected(self):
        self.start()
        with self.assertRaises(drive.DriveConflict):self.service.start('http://127.0.0.1:8765')
        with self.assertRaises(drive.DriveConflict):self.service.configure(CLIENT)
    def test_invalid_nonce_is_not_consumed_and_does_not_exchange_code(self):
        query=self.start()
        with self.assertRaises(ValueError):self.service.accept_callback({'state':'wrong','code':'secret','picked_file_ids':'file_one'})
        self.assertEqual(self.opener.requests,[])
        self.assertEqual(self.service.status()['status'],'awaiting_authorization')
        self.service.accept_callback({'state':query['state'],'error':'access_denied'})
        self.assertEqual(self.service.status()['status'],'cancelled')
    def test_expiry_cancel_and_callback_replay_are_rejected(self):
        query=self.start();self.now[0]=601
        self.assertEqual(self.service.status()['status'],'error')
        with self.assertRaises(ValueError):self.service.accept_callback({'state':query['state'],'code':'x','picked_file_ids':'file_one'})
        self.service.cancel();self.now[0]=0
        query,_,status=self.finish()
        self.assertEqual(status['status'],'completed')
        with self.assertRaises(ValueError):self.service.accept_callback({'state':query['state'],'code':'again','picked_file_ids':'file_one'})
    def test_invalid_callbacks_never_request_arbitrary_urls(self):
        query=self.start()
        for picked in ['../../x','https://evil.invalid/x','file_one,','x'*201]:
            with self.subTest(picked=picked),self.assertRaises(ValueError):
                self.service.accept_callback({'state':query['state'],'code':'x','picked_file_ids':picked})
        with self.assertRaises(ValueError):self.service.accept_callback({'state':query['state'],'code':['a','b'],'picked_file_ids':'file_one'})
        self.assertEqual(self.opener.requests,[])
    def test_complete_file_is_validated_registered_and_tokens_never_persist(self):
        _,_,status=self.finish()
        self.assertEqual((status['completed_files'],status['total_files'],status['bytes_downloaded']),(1,1,len(b'VIDEO-test-content')))
        self.assertEqual(status['imported'],[{'video_id':'video-file_one','name':'bebek_ş.mp4'}])
        path=Path(self.files[0]['path']);self.assertEqual(path.read_bytes(),b'VIDEO-test-content')
        self.assertEqual(list(self.path.rglob('*.part')),[])
        safe=json.dumps(status)
        for secret in [TOKEN,'fake-authorization-code',CLIENT['installed']['client_secret'],'not-saved',str(self.path)]:self.assertNotIn(secret,safe)
        self.assertNotIn(TOKEN,self.service.config_path.read_text())
        form=parse_qs(self.opener.requests[0].data.decode())
        self.assertEqual(form['grant_type'],['authorization_code']);self.assertIn('code_verifier',form)
        self.assertTrue(all(req.get_header('Authorization')=='Bearer '+TOKEN for req in self.opener.requests[1:]))
    def test_invalid_files_fail_but_later_selected_videos_continue(self):
        files={'bad':{'name':'../../bad.mp4','body':b'VIDEO'},'doc':{'name':'doc.mp4','mime':'application/pdf','body':b'PDF'},
               'ok':{'name':'ok.mp4','body':b'VIDEO-good'}}
        self.opener=FakeOpener(files);self.service=self.make();self.service.configure(CLIENT)
        _,_,status=self.finish('bad,doc,ok')
        self.assertEqual(status['status'],'partial');self.assertEqual(status['completed_files'],1)
        self.assertEqual(status['processed_files'],3);self.assertEqual(len(status['errors']),2)
    def test_duplicate_selected_ids_are_downloaded_once(self):
        _,_,status=self.finish('file_one,file_one')
        self.assertEqual(status['total_files'],1);self.assertEqual(len(self.files),1)
    def test_size_limit_and_truncation_leave_no_partial_or_registered_file(self):
        for item in [{'name':'x.mp4','body':b'VIDEO','size':20},
                     {'name':'x.mp4','body':b'VIDEO','content_length':7}]:
            with self.subTest(item=item):
                folder=self.path/str(len(list(self.path.iterdir())))
                opener=FakeOpener({'file_one':item})
                service=drive.DrivePickerService(folder,lambda v:self.fail('must not register'),lambda p:{'video_id':'bad'},{'.mp4'},max_bytes=10,opener=opener)
                service.configure(CLIENT);q=parse_qs(urlparse(service.start('http://127.0.0.1:8765')['authorization_url']).query)
                service.accept_callback({'state':q['state'],'code':'code','picked_file_ids':'file_one'});service._worker.join(5)
                self.assertEqual(service.status()['status'],'error');self.assertEqual(list(folder.rglob('*.part')),[]);self.assertEqual(list(folder.rglob('*.mp4')),[])
    def test_unreadable_video_is_not_published(self):
        self.opener=FakeOpener({'file_one':{'name':'x.mp4','body':b'<html>login</html>'}});self.service=self.make();self.service.configure(CLIENT)
        _,_,status=self.finish()
        self.assertEqual(status['status'],'error');self.assertEqual(self.files,[]);self.assertEqual(list(self.path.rglob('*.mp4')),[])
    def test_cancel_after_validation_removes_unregistered_final_video(self):
        inspect=self.service.inspect_video
        def inspect_then_cancel(path):
            video=inspect(path)
            self.service.cancel()
            return video
        self.service.inspect_video=inspect_then_cancel
        _,_,status=self.finish()
        self.assertEqual(status['status'],'cancelled');self.assertEqual(self.files,[])
        self.assertEqual(status['imported'],[])
        self.assertEqual(list(self.path.rglob('*.mp4')),[])
        self.assertEqual(list(self.path.rglob('*.part')),[])
    def test_failed_registration_removes_unlisted_video_and_hides_exception(self):
        def reject_registration(video):
            raise OSError('private registry path and credentials must not escape')
        self.service.on_video=reject_registration
        _,_,status=self.finish()
        self.assertEqual(status['status'],'error');self.assertEqual(status['completed_files'],0)
        self.assertIn('kaydedilemedi',status['errors'][0])
        self.assertNotIn('private registry',json.dumps(status))
        self.assertEqual(list(self.path.rglob('*.mp4')),[])
        self.assertEqual(list(self.path.rglob('*.part')),[])
    def test_cancellation_during_successful_registration_keeps_completed_video(self):
        register=self.service.on_video
        def register_then_cancel(video):
            result=register(video)
            self.service.cancel()
            return result
        self.service.on_video=register_then_cancel
        _,_,status=self.finish()
        self.assertEqual(status['status'],'cancelled');self.assertEqual(status['completed_files'],1)
        self.assertEqual(len(self.files),1)
        self.assertTrue(Path(self.files[0]['path']).is_file())
        self.assertEqual(list(self.path.rglob('*.part')),[])
    def test_authorization_and_quota_errors_are_safe_and_actionable(self):
        for status_code in [400,401,403,429]:
            with self.subTest(code=status_code):
                self.opener=FakeOpener(token_error=status_code);self.service=self.make();self.service.configure(CLIENT)
                _,_,status=self.finish();self.assertEqual(status['status'],'error')
                self.assertNotIn('secret response',json.dumps(status));self.assertTrue(status['errors'])

    def test_transient_get_failures_retry_then_publish_only_once(self):
        for code, reason in ((429, ''), (503, ''), (403, 'userRateLimitExceeded')):
            with self.subTest(code=code):
                failures = []
                original = FakeOpener()
                class TransientOpener:
                    def open(inner, request, timeout):
                        if request.get_method() == 'GET' and not failures:
                            failures.append(request.full_url)
                            body = json.dumps({'error': {'errors': [{'reason': reason}],
                                                          'message': 'private failure data'}}).encode()
                            raise HTTPError(request.full_url, code, 'temporary', {}, io.BytesIO(body))
                        return original.open(request, timeout)
                self.service = self.make(opener=TransientOpener())
                self.service.configure(CLIENT)
                self.files.clear()
                with patch.object(self.service, '_wait_for_retry') as wait:
                    _, _, status = self.finish()
                self.assertEqual(status['status'], 'completed')
                self.assertEqual(len(self.files), 1)
                wait.assert_called_once()
                self.assertNotIn('private failure data', json.dumps(status))

    def test_get_retries_are_bounded_and_permanent_errors_are_not_retried(self):
        for code, reason, expected in ((429, '', 4), (503, '', 4),
                                       (403, 'insufficientFilePermissions', 1),
                                       (403, 'accessNotConfigured', 1), (401, '', 1)):
            with self.subTest(code=code, reason=reason):
                calls = []
                class RejectOpener:
                    def open(inner, request, timeout):
                        calls.append(request)
                        body = json.dumps({'error': {'errors': [{'reason': reason}]}}).encode()
                        raise HTTPError(request.full_url, code, 'unavailable', {}, io.BytesIO(body))
                self.service = self.make(opener=RejectOpener())
                with patch.object(self.service, '_wait_for_retry') as wait:
                    with self.assertRaises(drive._DriveError) as raised:
                        self.service._open(Request(drive.API_ROOT + 'file_one'))
                self.assertEqual(len(calls), expected)
                self.assertEqual(wait.call_count, expected - 1)
                if reason == 'accessNotConfigured':
                    self.assertIn('Google Drive API', str(raised.exception))
                    self.assertTrue(raised.exception.stop)

    def test_token_post_is_never_replayed_even_on_transient_http_error(self):
        self.service = self.make(opener=FakeOpener(token_error=503))
        self.service.configure(CLIENT)
        with patch.object(self.service, '_wait_for_retry') as wait:
            _, _, status = self.finish()
        self.assertEqual(status['status'], 'error')
        self.assertEqual(len(self.service.opener.requests), 1)
        wait.assert_not_called()

    def test_network_failure_before_response_retries_safe_get(self):
        calls = []
        class OfflineThenReady:
            def open(inner, request, timeout):
                calls.append(request)
                if len(calls) == 1:
                    raise URLError('private network diagnostics')
                return Response(b'{}', request.full_url)
        self.service = self.make(opener=OfflineThenReady())
        with patch.object(self.service, '_wait_for_retry') as wait:
            self.assertEqual(self.service._json(Request(drive.API_ROOT+'file_one')), {})
        self.assertEqual(len(calls), 2)
        wait.assert_called_once()

    def test_cancellation_interrupts_retry_wait_without_another_request(self):
        cancelled = threading.Event()
        class CancelOnFailure:
            def open(inner, request, timeout):
                cancelled.set()
                raise HTTPError(request.full_url, 503, 'temporary', {}, io.BytesIO(b'{}'))
        self.service = self.make(opener=CancelOnFailure())
        with self.assertRaises(drive._Cancelled):
            self.service._open(Request(drive.API_ROOT+'file_one'), cancel=cancelled)

    def test_retry_after_and_jitter_stay_bounded(self):
        self.assertEqual(self.service._retry_delay(0, {'Retry-After': '30'}), 30)
        for header in ('invalid', '-10', 'Infinity', 'NaN', '999999'):
            with self.subTest(header=header):
                delay = self.service._retry_delay(2, {'Retry-After': header})
                self.assertGreaterEqual(delay, 4)
                self.assertLess(delay, 5)
    def test_redirects_to_non_google_hosts_are_blocked_and_bearer_is_stripped(self):
        handler=drive._SafeRedirect();request=Request(drive.API_ROOT+'file_one?alt=media',headers={'Authorization':'Bearer '+TOKEN})
        request._drive_content=True
        for url in ['http://localhost/x','https://evil.invalid/x','https://drive.googleusercontent.com.evil.invalid/x',
                    'https://www.googleapis.com/not-drive','https://www.googleapis.com:bad/drive/v3/files/a']:
            with self.subTest(url=url),self.assertRaises(drive._DriveError):handler.redirect_request(request,None,302,'redirect',{},url)
        allowed=handler.redirect_request(request,None,302,'redirect',{},'https://abc.googleusercontent.com/download')
        self.assertIsNone(allowed.get_header('Authorization'))
        auth=Request(drive.TOKEN_URL,data=b'code=x');auth._drive_content=False
        with self.assertRaises(drive._DriveError):handler.redirect_request(auth,None,302,'redirect',{},'https://www.googleapis.com/drive/v3/files/a')
    def test_unexpected_final_response_host_is_rejected(self):
        self.opener=FakeOpener({'file_one':{'name':'x.mp4','body':b'VIDEO','final_url':'https://evil.invalid/leak'}})
        self.service=self.make();self.service.configure(CLIENT)
        _,_,status=self.finish();self.assertEqual(status['status'],'error');self.assertEqual(self.files,[])
    def test_cancel_pending_selection_keeps_previous_completed_files(self):
        self.finish();self.assertEqual(len(self.files),1)
        query=self.start();self.service.cancel()
        self.assertEqual(self.service.status()['status'],'cancelled')
        with self.assertRaises(ValueError):self.service.accept_callback({'state':query['state'],'code':'x','picked_file_ids':'file_one'})
        self.assertTrue(Path(self.files[0]['path']).is_file())
    def test_cancel_stream_removes_only_owned_incomplete_download(self):
        entered,release=threading.Event(),threading.Event()
        class SlowResponse(Response):
            def read(self,size=-1):
                if self.tell()>=1024*1024:
                    entered.set();release.wait(3)
                return super().read(size)
        class SlowOpener(FakeOpener):
            def open(self,request,timeout):
                if 'alt=media' in request.full_url:
                    body=b'VIDEO'+b'x'*(2*1024*1024)
                    return SlowResponse(body,request.full_url,{'Content-Length':str(len(body))})
                return super().open(request,timeout)
        self.opener=SlowOpener({'file_one':{'name':'big.mp4','body':b'VIDEO'+b'x'*(2*1024*1024)}})
        self.service=self.make();self.service.configure(CLIENT)
        q=self.start();self.service.accept_callback({'state':q['state'],'code':'x','picked_file_ids':'file_one'})
        self.assertTrue(entered.wait(3));self.service.cancel();release.set();self.service._worker.join(5)
        self.assertEqual(self.service.status()['status'],'cancelled');self.assertEqual(self.files,[])
        self.assertEqual(list(self.path.rglob('*.part')),[])
    def test_corrupt_saved_configuration_does_not_crash_the_app(self):
        self.service.config_path.write_text('not-json')
        self.assertFalse(self.make().status()['configured'])

    @staticmethod
    def archive(entries):
        output=io.BytesIO()
        with zipfile.ZipFile(output,'w',zipfile.ZIP_DEFLATED) as archive:
            for name,body in entries: archive.writestr(name,body)
        return output.getvalue()

    def test_selected_zip_adds_multiple_videos_and_counts_one_source(self):
        self.opener.files['bundle']={'name':'babies.zip','mime':'application/zip',
            'body':self.archive([('first/one.mp4',b'VIDEO-one'),('second/two.mov',b'VIDEO-two'),('notes.txt',b'ignored')])}
        query,_,status=self.finish('bundle')
        self.assertIn('application/zip',query['mimetypes'][0])
        self.assertEqual(status['status'],'completed')
        self.assertEqual((status['completed_files'],status['total_files'],status['imported_video_count']),(1,1,2))
        self.assertEqual({video['name'] for video in self.files},{'one.mp4','two.mov'})
        self.assertTrue(all(Path(video['path']).is_file() for video in self.files))
        self.assertFalse(list(self.path.rglob('*.zip')))

    def test_zip_bad_video_is_reported_while_valid_video_remains_registered(self):
        self.opener.files['bundle']={'name':'babies.zip','mime':'application/x-zip-compressed',
            'body':self.archive([('good.mp4',b'VIDEO-ok'),('bad.mp4',b'invalid')])}
        _,_,status=self.finish('bundle')
        self.assertEqual(status['status'],'partial')
        self.assertEqual(status['imported_video_count'],1)
        self.assertEqual(self.files[0]['name'],'good.mp4')
        self.assertTrue(status['errors'])
        self.assertFalse(list(self.path.rglob('bad.mp4')))

    def test_unsafe_zip_does_not_publish_even_its_valid_video(self):
        self.opener.files['bundle']={'name':'bad.zip','mime':'application/zip',
            'body':self.archive([('good.mp4',b'VIDEO-ok'),('../escape.mp4',b'VIDEO-escape')])}
        _,_,status=self.finish('bundle')
        self.assertEqual(status['status'],'error')
        self.assertEqual(self.files,[])
        self.assertFalse(list(self.path.rglob('escape.mp4')))

    def test_cancelling_zip_registration_keeps_only_already_registered_video(self):
        self.opener.files['bundle']={'name':'babies.zip','mime':'application/zip',
            'body':self.archive([('one.mp4',b'VIDEO-one'),('two.mp4',b'VIDEO-two')])}
        def register(video):
            self.files.append(video)
            self.service.cancel()
            return video
        self.service.on_video=register
        _,_,status=self.finish('bundle')
        self.assertEqual(status['status'],'cancelled')
        self.assertEqual(status['imported_video_count'],1)
        self.assertEqual(len(self.files),1)
        self.assertTrue(Path(self.files[0]['path']).is_file())
        self.assertFalse(list(self.path.rglob('two.mp4')))


class PublisherDriveChecks(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='publisher_drive_test_')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.application = self.root/'application/google_drive_app.json'
        self.application.parent.mkdir()
        self.application.write_text(json.dumps(CLIENT))

    def make(self, data_name='user', opener=None):
        data = self.root/data_name
        registered = []
        def inspect(path):
            if not path.read_bytes().startswith(b'VIDEO'):
                raise ValueError('invalid video')
            return dict(video_id=data_name+'-'+path.parent.name, name=path.name, path=str(path))
        def register(video):
            registered.append(video)
            return video
        service = drive.DrivePickerService(data, register, inspect, {'.mp4'},
            opener=opener or FakeOpener(), application_config=self.application)
        return service, registered

    @staticmethod
    def query(service):
        return parse_qs(urlparse(service.start('http://127.0.0.1:8765')['authorization_url']).query)

    def local_config(self, data_name, value):
        path = self.root/data_name/'google_drive/client.json'
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(value))
        return path

    def test_publisher_identity_takes_precedence_over_saved_per_user_identity(self):
        local = {'installed': {'client_id':'456-local-fixture.apps.googleusercontent.com', 'client_secret':'local-fixture'}}
        stored = self.local_config('user', local)
        before = stored.read_bytes()
        service, _ = self.make()
        state = service.status()
        self.assertEqual(state['configuration_source'], 'publisher')
        self.assertTrue(state['configured'])
        self.assertEqual(self.query(service)['client_id'], [CLIENT['installed']['client_id']])
        self.assertEqual(stored.read_bytes(), before)
        self.assertEqual(service.opener.requests, [], 'Loading an identity is not Google account authentication')

    def test_missing_publisher_identity_does_not_fall_back_to_user_configuration(self):
        self.local_config('user', CLIENT)
        self.application.unlink()
        service, _ = self.make()
        state = service.status()
        self.assertFalse(state['configured'])
        self.assertEqual(state['configuration_source'], 'missing')
        with self.assertRaisesRegex(ValueError, 'yayıncı'):
            service.start('http://127.0.0.1:8765')
        self.assertEqual(service.opener.requests, [])

    def test_invalid_publisher_identity_fails_closed_without_private_contents(self):
        self.local_config('user', CLIENT)
        for payload in (b'{"private-app-content":', b'x'*65537,
                        json.dumps({'web':CLIENT['installed']}).encode()):
            with self.subTest(payload=payload[:20]):
                self.application.write_bytes(payload)
                service, _ = self.make()
                state = service.status()
                self.assertFalse(state['configured'])
                self.assertEqual((state['status'], state['configuration_source']), ('error','invalid_publisher'))
                self.assertNotIn('private-app-content', json.dumps(state))
                with self.assertRaises(ValueError):
                    service.start('http://127.0.0.1:8765')
                self.assertEqual(service.opener.requests, [])

    def test_end_user_cannot_replace_publisher_identity_even_when_missing(self):
        for missing in (False, True):
            with self.subTest(missing=missing):
                if missing:
                    self.application.unlink()
                service, _ = self.make()
                with self.assertRaisesRegex(drive.DriveConflict, 'yayıncı'):
                    service.configure(CLIENT)
                self.assertFalse(service.config_path.exists())

    def test_status_exposes_no_client_configuration_or_google_account_secrets(self):
        service, _ = self.make()
        self.query(service)
        pending = dict(service._pending)
        state = json.dumps(service.status())
        for value in (CLIENT['installed']['client_id'], CLIENT['installed']['client_secret'],
                      str(self.application), pending['state'], pending['verifier']):
            self.assertNotIn(value, state)
        self.assertNotIn('account_connected', service.status())

    def test_publisher_identity_is_loaded_at_startup_and_not_changed_by_user_or_disk_refresh(self):
        service, _ = self.make()
        updated = {'installed': {'client_id':'456-updated-fixture.apps.googleusercontent.com', 'client_secret':'new-fixture'}}
        self.application.write_text(json.dumps(updated))
        self.assertEqual(self.query(service)['client_id'], [CLIENT['installed']['client_id']])
        restarted, _ = self.make('restarted')
        self.assertEqual(self.query(restarted)['client_id'], [updated['installed']['client_id']])

    def test_shared_application_identity_does_not_share_account_authorization_or_files(self):
        class AccountOpener(FakeOpener):
            def __init__(self, token):
                super().__init__()
                self.token = token
            def open(self, request, timeout):
                if request.full_url == drive.TOKEN_URL:
                    self.requests.append(request)
                    return Response(json.dumps({'access_token':self.token,'token_type':'Bearer'}).encode(), drive.TOKEN_URL)
                return super().open(request, timeout)
        first, files_one = self.make('first', AccountOpener('account-one-fixture-token'))
        second, files_two = self.make('second', AccountOpener('account-two-fixture-token'))
        q1, q2 = self.query(first), self.query(second)
        self.assertEqual(q1['client_id'], q2['client_id'])
        self.assertNotEqual(q1['state'], q2['state'])
        self.assertNotEqual(q1['code_challenge'], q2['code_challenge'])
        with self.assertRaises(ValueError):
            second.accept_callback({'state':q1['state'],'code':'crossed','picked_file_ids':'file_one'})
        self.assertEqual(second.opener.requests, [])
        for service, query in ((first,q1),(second,q2)):
            service.accept_callback({'state':query['state'],'code':'fake-code','picked_file_ids':'file_one'})
            service._worker.join(timeout=5)
            self.assertFalse(service._worker.is_alive())
            self.assertEqual(service.status()['status'], 'completed')
            self.assertTrue(all(request.get_header('Authorization')=='Bearer '+service.opener.token
                                for request in service.opener.requests[1:]))
        self.assertNotEqual(files_one[0]['path'], files_two[0]['path'])
        for path in self.root.rglob('*'):
            if path.is_file():
                payload = path.read_bytes()
                self.assertNotIn(b'account-one-fixture-token', payload)
                self.assertNotIn(b'account-two-fixture-token', payload)


if __name__=='__main__':
    unittest.main(verbosity=2)
