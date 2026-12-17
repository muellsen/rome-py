"""Retrieve and extract the checksum-pinned, author-linked I-LAMM source."""
import json,tarfile
from pathlib import Path
from fetch_sources import ROOT,fetch


def main():
    record=json.loads((ROOT/'sources/ilamm-reference.json').read_text())
    entry=dict(path='sources/ilamm-reference.tar.gz',sha256=record['archive_sha256'],
               url=record['repository'].replace('https://github.com/','https://api.github.com/repos/')+'/tarball/'+record['commit'])
    fetch(entry)
    target=ROOT/'sources/private/ilamm-reference'
    with tarfile.open(ROOT/entry['path']) as archive:
        for member in archive.getmembers():
            parts=Path(member.name).parts[1:]
            if not member.isfile() or not parts or Path(member.name).suffix in ('.o','.so','.dll'):continue
            if '..' in parts:raise ValueError('Unsafe archive path')
            destination=target.joinpath(*parts);contents=archive.extractfile(member).read()
            if destination.exists() and destination.read_bytes()!=contents:raise ValueError('Changed extracted source')
            destination.parent.mkdir(parents=True,exist_ok=True)
            if not destination.exists():destination.write_bytes(contents)
    print('Verified I-LAMM source:',record['commit'])


if __name__=='__main__':main()
