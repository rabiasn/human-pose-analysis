"""Video-level handoff reporting; no model execution or source-video writes."""
import csv
import importlib.util
import io
import json
import sqlite3
import sys
import tempfile
import unittest
import os
from unittest.mock import patch
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('tracking_server', ROOT/'app/pose_comparison_v1/server.py')
app = importlib.util.module_from_spec(spec)
spec.loader.exec_module(app)


class VideoTrackingChecks(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='pose_tracking_')
        self.addCleanup(self.temp.cleanup)
        self.previous = app.DATA
        app.DATA = Path(self.temp.name)
        self.addCleanup(setattr, app, 'DATA', self.previous)
        app.JOBS.clear(); app.VIDEOS.clear(); app.MEDIA.clear(); app.TRACKING_METADATA.clear()

    def job(self, identity, video='v1', step=5, signature='aaaa', status='completed', n=33, den=33):
        return dict(id=identity, video_id=video, name=video+'.mp4', frame_step=step, sample_limit=None,
            libraries=['mediapipe'], model_signature=signature, status=status,
            summary=[dict(library='mediapipe', sampled_frames=2, processed_frames=1, error_frames=1,
                cancelled_frames=0, native_available_total=n, native_expected_total=den,
                common_available_total=12, common_expected_total=12)])

    def test_separate_video_protocol_and_model_rows_latest_attempt_only(self):
        app.JOBS.extend([self.job('old', n=0), self.job('new'), self.job('v2',video='v2'),
            self.job('other-step',step=10),self.job('other-model',signature='bbbb')])
        rows=app.video_tracking_summary()['rows']
        self.assertEqual(len(rows),4)
        self.assertNotIn('old',{r['job_id'] for r in rows})
        self.assertEqual({r['video_id'] for r in rows},{'v1','v2'})
        self.assertEqual({r['frame_step'] for r in rows},{5,10})
        self.assertEqual({r['model_signature'] for r in rows},{'aaaa','bbbb'})
        self.assertTrue(all(r['native_available_total']==33 for r in rows))

    def test_error_counts_stay_next_to_processed_only_point_ratio(self):
        app.JOBS.append(self.job('one'))
        row=app.video_tracking_summary()['rows'][0]
        self.assertEqual((row['processed_frames'],row['sampled_frames'],row['error_frames']),(1,2,1))
        self.assertEqual(row['native_coverage_pct'],100)
        self.assertIn('hatalı kareler',app.video_tracking_summary()['note'])

    def test_failure_replaces_older_success_without_fake_zero_observations(self):
        failed=self.job('failure',status='error');failed.pop('summary')
        app.JOBS.extend([self.job('old'),failed])
        rows=app.video_tracking_summary()['rows']
        self.assertEqual(len(rows),1)
        row=rows[0]
        self.assertEqual((row['job_id'],row['status']),('failure','error'))
        self.assertIsNone(row['sampled_frames']);self.assertIsNone(row['native_coverage_pct'])

    def test_unanalysed_video_and_readonly_human_interval_count(self):
        database=app.DATA/'annotations.sqlite3'
        with sqlite3.connect(database) as connection:
            connection.execute('CREATE TABLE annotations (video_id TEXT, deleted_at TEXT)')
            connection.executemany('INSERT INTO annotations VALUES (?,?)',[('v1',None),('v1','deleted'),('v2',None)])
        before=database.read_bytes()
        app.VIDEOS.update(v1=dict(name='one.mp4',fps=29.97,duration=10),v3=dict(name='three.mp4',fps=60,duration=3))
        rows=app.video_tracking_summary()['rows']
        first=next(r for r in rows if r['video_id']=='v1')
        third=next(r for r in rows if r['video_id']=='v3')
        self.assertEqual((first['annotation_count'],first['annotation_state']),(1,'has_intervals'))
        self.assertEqual((third['status'],third['annotation_state']),('not_started','no_intervals'))
        self.assertEqual(first['source_fps'],29.97)
        self.assertIsNone(first['library']);self.assertIsNone(first['processed_frames'])
        self.assertEqual(database.read_bytes(),before)
        self.assertNotIn('completed',first['annotation_state'])

    def test_resumed_in_progress_run_does_not_present_previous_counts_as_current(self):
        app.JOBS.append(self.job('running',status='running'))
        row=app.video_tracking_summary()['rows'][0]
        self.assertEqual(row['status'],'running')
        self.assertIsNone(row['processed_frames']);self.assertIsNone(row['native_available_total'])

    def test_each_library_keeps_own_status_and_error_in_partial_analysis(self):
        result=app.DATA/'result.json'
        result.write_text(json.dumps(dict(video=dict(name='one.mp4',fps=30,duration=2),summary=[],
            library_status=dict(mediapipe=dict(status='COMPLETE',error=None),
                deepercut=dict(status='ERROR',error='Docker worker failed')))))
        job=self.job('partial',status='partial');job['libraries']=['mediapipe','deepercut'];job['result_path']=str(result)
        app.JOBS.append(job)
        rows=app.video_tracking_summary()['rows']
        mp=next(r for r in rows if r['library']=='mediapipe')
        dc=next(r for r in rows if r['library']=='deepercut')
        self.assertEqual((mp['analysis_status'],mp['library_status']),('partial','completed'))
        self.assertEqual((dc['analysis_status'],dc['library_status']),('partial','error'))
        self.assertEqual(dc['library_error'],'Docker worker failed')
        self.assertIsNone(mp['library_error'])

    def test_video_filter_applies_to_rows_and_download_but_preserves_all_options(self):
        app.JOBS.extend([self.job('one'),self.job('two',video='v2')])
        result=app.video_tracking_summary('v2')
        self.assertEqual({r['video_id'] for r in result['rows']},{'v2'})
        self.assertEqual({v['video_id'] for v in result['videos']},{'v1','v2'})
        path=app.MEDIA[result['downloads']['summary_csv'].rsplit('/',1)[-1]]
        self.assertEqual({r['video_id'] for r in csv.DictReader(io.StringIO(path.read_text(encoding='utf-8-sig')))},{'v2'})
        with self.assertRaises(ValueError): app.video_tracking_summary('missing')

    def test_metadata_cache_reuses_unchanged_revision_and_invalidates_same_size_edit(self):
        result=app.DATA/'result.json'
        payload=dict(video=dict(name='first.mp4'),summary=[],library_status={},
            samples=[dict(raw_points=['must not remain cached'])])
        result.write_text(json.dumps(payload))
        read=Path.read_text
        reads=[]
        def spy(path,*args,**kwargs):
            reads.append(str(path));return read(path,*args,**kwargs)
        with patch.object(Path,'read_text',spy):
            first=app.tracking_result_metadata(result)
            first['video']['name']='caller mutation'
            self.assertEqual(app.tracking_result_metadata(result)['video']['name'],'first.mp4')
            self.assertEqual(len(reads),1)
            stamp=result.stat()
            payload['video']['name']='other.mp4'  # same byte count; mtime must invalidate
            result.write_text(json.dumps(payload))
            self.assertEqual(result.stat().st_size,stamp.st_size)
            os.utime(result,ns=(stamp.st_atime_ns,stamp.st_mtime_ns+1000000000))
            self.assertEqual(app.tracking_result_metadata(result)['video']['name'],'other.mp4')
            self.assertEqual(len(reads),2)
        self.assertEqual(len(app.TRACKING_METADATA),1)
        cached=next(iter(app.TRACKING_METADATA.values()))
        self.assertEqual(set(cached),{'video','summary','library_status','model_signature'})
        self.assertNotIn('must not remain cached',repr(cached))

    def test_metadata_cache_is_bounded_and_video_filter_skips_unrelated_files(self):
        with patch.object(app,'TRACKING_METADATA_LIMIT',2):
            for index in range(3):
                path=app.DATA/f'result{index}.json';path.write_text(json.dumps(dict(video=dict(name=f'{index}.mp4'))))
                app.tracking_result_metadata(path)
            self.assertEqual(len(app.TRACKING_METADATA),2)
            self.assertTrue(all(not key[0].endswith('result0.json') for key in app.TRACKING_METADATA))
        for index in range(2):
            job=self.job(f'job{index}',video=f'v{index}')
            job['result_path']=str(app.DATA/f'result{index}.json');app.JOBS.append(job)
        with patch.object(app,'tracking_result_metadata',wraps=app.tracking_result_metadata) as read:
            filtered=app.video_tracking_summary('v1')
            self.assertEqual(read.call_count,1)
            self.assertTrue(read.call_args.args[0].endswith('result1.json'))
            self.assertEqual({v['video_id'] for v in filtered['videos']},{'v0','v1'})
            self.assertEqual({row['video_id'] for row in filtered['rows']},{'v1'})

    def test_csv_identity_and_formula_safety_preserves_source_text(self):
        app.VIDEOS['v1']=dict(name='=HYPERLINK("https://example.invalid")',fps=30,duration=2)
        result=app.video_tracking_summary()
        path=app.MEDIA[result['downloads']['summary_csv'].rsplit('/',1)[-1]]
        row=next(csv.DictReader(io.StringIO(path.read_text(encoding='utf-8-sig'))))
        self.assertTrue(row['video_name'].startswith("'="))
        self.assertTrue(result['rows'][0]['video_name'].startswith('='))
        self.assertEqual(row['video_id'],'v1')

    def test_result_metadata_and_corrupt_file_remain_explicit(self):
        result=app.DATA/'result.json'
        result.write_text(json.dumps(dict(video=dict(name='original.mp4',fps=24,duration=4),summary=[])))
        one=self.job('one');one['result_path']=str(result)
        app.JOBS.append(one)
        row=app.video_tracking_summary()['rows'][0]
        self.assertEqual((row['video_name'],row['source_fps']),('original.mp4',24))
        result.write_text('{broken')
        row=app.video_tracking_summary()['rows'][0]
        self.assertFalse(row['result_available']);self.assertIn('okunamadı',row['error'])


if __name__=='__main__': unittest.main(verbosity=2)
