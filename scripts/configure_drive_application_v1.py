"""Publisher-only setup for the downloadable app's shared Google identity.

Run once after creating a Desktop OAuth client for this application. Ordinary
users never run this script or create their own Cloud project. This copies only
the Desktop application's public-client fields, never Google account tokens.
It validates the file format locally; it does not verify or contact Google.
"""
from __future__ import annotations

import argparse
import json
import os
import secrets
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / 'app/pose_comparison_v1'
DEFAULT_OUTPUT = APP / 'google_drive_app.json'
sys.path.insert(0, str(APP))
from google_drive_picker_v1 import _read_credential


def configure_application(input_path, output=DEFAULT_OUTPUT, *, replace=False):
    """Validate first and atomically publish a sanitized client configuration."""
    source = Path(input_path).expanduser()
    cleaned = _read_credential(source)
    target = Path(output).expanduser()
    if target.exists() and not replace:
        raise FileExistsError('Yayıncı ayarı zaten var; değiştirmek için --replace kullanın.')
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.parent / ('.drive-app-' + secrets.token_hex(12) + '.tmp')
    try:
        descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descriptor, 'w', encoding='utf-8') as handle:
            json.dump(cleaned, handle, ensure_ascii=False, indent=2)
            handle.write('\n')
            handle.flush()
            os.fsync(handle.fileno())
        if replace:
            os.replace(temporary, target)
        else:
            # An atomic, no-overwrite commit also handles a concurrent setup.
            os.link(temporary, target)
        return target
    finally:
        temporary.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('oauth_json', type=Path, help='Google Cloud Desktop OAuth JSON dosyası')
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT,
                        help='Yayıncı uygulama ayarının hedef dosyası')
    parser.add_argument('--replace', action='store_true', help='Var olan yayıncı ayarını değiştir')
    args = parser.parse_args(argv)
    try:
        configure_application(args.oauth_json, args.output, replace=args.replace)
    except (OSError, ValueError, TypeError):
        # File paths and credential contents need not enter logs or a support
        # screenshot. In particular, malformed JSON exceptions contain input.
        print('Yayıncı ayarı kaydedilemedi. Geçerli bir Desktop OAuth JSON dosyası seçin; '
              'hedef ayar zaten varsa yalnız değiştirmek istediğinizde --replace kullanın.',
              file=sys.stderr)
        return 1
    print('Google Drive yayıncı ayarı kaydedildi. Uygulamayı yeniden başlatın ve '
          'dağıtım paketini yeniden oluşturun. Gerçek Google hesabıyla bağlantı '
          'testi ayrıca tamamlanmalıdır.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
