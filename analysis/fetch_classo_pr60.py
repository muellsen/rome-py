"""Fetch the explicitly pinned PR60 reference without selecting a moving branch."""
import json
from urllib.error import URLError
from pipeline import ROOT
from fetch_sources import fetch

if __name__=='__main__':
    metadata=json.loads((ROOT/'sources/classo-pr60.json').read_text())
    entry=dict(path='sources/classo-pr60.tar.gz',url=metadata['archive_url'],
               sha256=metadata['archive_sha256'])
    try:
        fetch(entry)
    except (ValueError,URLError,TimeoutError):
        # GitHub can repackage identical trees with different compressed bytes.
        # The preserved release asset must still match the original full checksum.
        entry['url']=('https://github.com/muellsen/rome-py/releases/download/'
                      'jcgs-draft-2026-12-17/classo-pr60.tar.gz')
        fetch(entry)
    print('Verified c-lasso PR60:',metadata['selected_commit'])
