"""Owned temporary ZIP extraction/cancellation checks; no models or real media."""
import hashlib
import io
from pathlib import Path
import sys
import tempfile
import threading
import unittest
import zipfile
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'app/pose_comparison_v1'))
from video_import_v1 import import_video_source, VideoImportError, VideoImportCancelled

class VideoImportChecks(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(prefix='video_import_checks_')
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.source=self.root/'bundle.zip'
        self.output=self.root/'videos'
    def archive(self,entries):
        with zipfile.ZipFile(self.source,'w',zipfile.ZIP_DEFLATED) as archive:
            for name,body in entries: archive.writestr(name,body)
    @staticmethod
    def inspect(path):
        if not path.read_bytes().startswith(b'VIDEO'): raise RuntimeError('private decoder detail')
        return {'video_id':hashlib.sha256(str(path).encode()).hexdigest()[:16], 'name':path.name,'path':str(path),'duration':1}
    def run_import(self,**kwargs):
        return import_video_source(self.source,self.output,self.inspect,{'.mp4'},**kwargs)
    def test_duplicate_basenames_are_kept_in_separate_owned_directories(self):
        self.archive([('a/same.mp4',b'VIDEO-A'),('b/same.mp4',b'VIDEO-B')])
        original=self.source.read_bytes(); result=self.run_import()
        self.assertEqual(len(result['videos']),2)
        self.assertEqual({Path(row['path']).read_bytes() for row in result['videos']},{b'VIDEO-A',b'VIDEO-B'})
        self.assertEqual(self.source.read_bytes(),original)
    def test_existing_output_is_never_deleted_or_reused(self):
        self.archive([('one.mp4',b'VIDEO-A')]); self.output.mkdir()
        owned=self.output/'keep.txt'; owned.write_text('existing')
        with self.assertRaises(FileExistsError): self.run_import()
        self.assertEqual(owned.read_text(),'existing')
    def test_cancellation_after_decoding_removes_only_unpublished_output(self):
        self.archive([('one.mp4',b'VIDEO-A'),('two.mp4',b'VIDEO-B')]); cancelled=threading.Event()
        def inspect(path):
            row=self.inspect(path); cancelled.set(); return row
        with self.assertRaises(VideoImportCancelled):
            import_video_source(self.source,self.output,inspect,{'.mp4'},cancelled)
        self.assertFalse(self.output.exists()); self.assertTrue(self.source.is_file())
    def test_size_and_count_limits_reject_before_creating_output(self):
        self.archive([('one.mp4',b'VIDEO-A'),('two.mp4',b'VIDEO-B')])
        for limits in ({'max_video_bytes':3},{'max_total_bytes':10},{'max_videos':1},{'max_entries':1}):
            with self.subTest(limits=limits),self.assertRaises(VideoImportError): self.run_import(**limits)
            self.assertFalse(self.output.exists())
    def test_invalid_decoder_output_is_reported_without_private_exception(self):
        self.archive([('good.mp4',b'VIDEO-A'),('bad.mp4',b'invalid')]); result=self.run_import()
        self.assertEqual(len(result['videos']),1); self.assertEqual(len(result['errors']),1)
        self.assertNotIn('private decoder',result['errors'][0]); self.assertFalse(list(self.output.rglob('bad.mp4')))
    def test_nested_archives_are_not_recursively_extracted(self):
        nested=io.BytesIO()
        with zipfile.ZipFile(nested,'w') as archive: archive.writestr('inside.mp4',b'VIDEO-inner')
        self.archive([('nested.zip',nested.getvalue()),('outer.mp4',b'VIDEO-outer')])
        result=self.run_import(); self.assertEqual([row['name'] for row in result['videos']],['outer.mp4'])
        self.assertFalse(list(self.output.rglob('*.zip')))

if __name__=='__main__': unittest.main()
