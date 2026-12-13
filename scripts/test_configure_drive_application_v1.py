"""Publisher setup uses temporary fixtures only; no real credentials or network."""
import contextlib
import importlib.util
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('publisher_setup', ROOT/'scripts/configure_drive_application_v1.py')
setup = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(setup)
CLIENT = {'installed': {'client_id': '123-publisher-fixture.apps.googleusercontent.com',
                        'client_secret': 'GOCSPX-publisher-fixture'}}


class PublisherSetupChecks(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='pose_publisher_setup_')
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.input = self.root/'downloaded.json'
        self.input.write_text(json.dumps(CLIENT))
        self.output = self.root/'app/google_drive_app.json'

    def test_sanitized_desktop_identity_is_saved_without_account_tokens_or_endpoints(self):
        self.input.write_text(json.dumps({**CLIENT, 'access_token': 'account-access-fixture',
            'refresh_token': 'account-refresh-fixture',
            'installed': {**CLIENT['installed'], 'auth_uri': 'https://untrusted.invalid',
                          'project_id': 'not-needed-for-the-picker'}}))
        before = self.input.read_bytes()
        result = setup.configure_application(self.input, self.output)
        self.assertEqual(result, self.output)
        self.assertEqual(json.loads(self.output.read_text()), CLIENT)
        self.assertEqual(os.stat(self.output).st_mode & 0o777, 0o600)
        self.assertEqual(self.input.read_bytes(), before)
        self.assertFalse(list(self.output.parent.glob('.drive-app-*')))

    def test_existing_configuration_is_preserved_unless_replace_is_explicit(self):
        self.output.parent.mkdir()
        self.output.write_bytes(b'previous configuration')
        with self.assertRaises(FileExistsError):
            setup.configure_application(self.input, self.output)
        self.assertEqual(self.output.read_bytes(), b'previous configuration')
        setup.configure_application(self.input, self.output, replace=True)
        self.assertEqual(json.loads(self.output.read_text()), CLIENT)

    def test_invalid_or_oversized_input_never_creates_output(self):
        for payload in (b'{broken', b'x'*65537,
                        json.dumps({'web': CLIENT['installed']}).encode(),
                        json.dumps({'access_token': 'not-a-desktop-client'}).encode()):
            with self.subTest(payload=payload[:20]):
                self.input.write_bytes(payload)
                with self.assertRaises((ValueError, TypeError)):
                    setup.configure_application(self.input, self.output)
                self.assertFalse(self.output.exists())
                self.assertFalse(self.output.parent.exists())

    def test_no_overwrite_commit_handles_a_concurrent_writer(self):
        original_link = os.link
        def concurrent_link(source, target):
            Path(target).write_bytes(b'concurrent publisher configuration')
            return original_link(source, target)
        with patch.object(setup.os, 'link', side_effect=concurrent_link):
            with self.assertRaises(FileExistsError):
                setup.configure_application(self.input, self.output)
        self.assertEqual(self.output.read_bytes(), b'concurrent publisher configuration')
        self.assertFalse(list(self.output.parent.glob('.drive-app-*')))

    def test_cli_never_prints_client_or_account_values_on_success_or_failure(self):
        output, errors = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
            self.assertEqual(setup.main([str(self.input), '--output', str(self.output)]), 0)
        self.assertIn('yayıncı ayarı kaydedildi', output.getvalue())
        self.assertNotIn(CLIENT['installed']['client_id'], output.getvalue()+errors.getvalue())
        self.assertNotIn(CLIENT['installed']['client_secret'], output.getvalue()+errors.getvalue())
        self.input.write_text('{"secret-user-text":')
        output, errors = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
            self.assertEqual(setup.main([str(self.input), '--output', str(self.output), '--replace']), 1)
        self.assertNotIn('secret-user-text', errors.getvalue())
        self.assertEqual(json.loads(self.output.read_text()), CLIENT)


if __name__ == '__main__':
    unittest.main(verbosity=2)
