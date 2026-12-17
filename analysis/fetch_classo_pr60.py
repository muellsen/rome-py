"""Fetch the explicitly pinned PR60 reference without selecting a moving branch."""
import json
from pipeline import ROOT
from fetch_sources import fetch

if __name__=='__main__':
    metadata=json.loads((ROOT/'sources/classo-pr60.json').read_text())
    fetch(dict(path='sources/classo-pr60.tar.gz',url=metadata['archive_url'],
               sha256=metadata['archive_sha256']))
    print('Verified c-lasso PR60:',metadata['selected_commit'])
