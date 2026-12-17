"""Reject unsafe or corrupted public result archives before writing any file."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
import zipfile
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'analysis'))
from paper_archive import rebuild


class PaperArchiveTests(unittest.TestCase):
    def check_rejected(self,name,checksum,message):
        content=b'unchanged'
        with tempfile.TemporaryDirectory() as folder:
            archive=Path(folder)/'results.zip'
            with zipfile.ZipFile(archive,'w') as bundle:
                bundle.writestr(name,content)
                bundle.writestr('paper-results.json',json.dumps(dict(
                    sources={},inputs={name:checksum},outputs={})))
            with self.assertRaisesRegex(ValueError,message):rebuild(archive)

    def test_parent_path_is_rejected(self):
        self.check_rejected('analysis/outputs/../../escape.json',
                            hashlib.sha256(b'unchanged').hexdigest(),'Unsafe archive path')

    def test_corrupted_payload_is_rejected(self):
        self.check_rejected('analysis/outputs/archive-test-unwritten.json','0'*64,
                            'Changed archive result')
