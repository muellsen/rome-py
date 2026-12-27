"""Publish or rebuild the paper figures from checksum-verified saved results.

This archive reproduces displays, not the original timed computations.
Unpublished AMP source and historical machine-specific manifests are excluded.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import zipfile
from pipeline import ROOT, OUT, digest, verify, capture, save

SOURCES = ['analysis/paper_figures.py', 'analysis/configs/figures.json',
           'analysis/paper_archive.py', 'analysis/pipeline.py', 'analysis/render_optimized.py',
           'analysis/manuscript_results.py',
           'sources/legacy-kernels/fast_estimator.py',
           'sources/legacy-kernels/qualified_path.py']
DEFAULT = ROOT/'dist/paper-results.zip'


def create(destination):
    provenance = OUT/'paper-figures/provenance.json'
    manifest = json.loads(provenance.read_text())
    verify(manifest, source_paths=['analysis/paper_figures.py', 'analysis/configs/figures.json',
                                  'analysis/pipeline.py', 'analysis/render_optimized.py'])
    inputs = {n: h for n,h in manifest['inputs'].items()
              if n.startswith('analysis/outputs/') and not n.endswith('provenance.json')}
    files = {**inputs, **manifest['outputs']}
    for name in files:
        path = ROOT/name
        if path.suffix in ('.json','.qmd','.tsv') and '/Users/' in path.read_text():
            raise ValueError('Local path in public result: '+name)
    provenance_records={}
    for name in manifest['inputs']:
        if not name.endswith('provenance.json'): continue
        original=json.loads((ROOT/name).read_text())
        provenance_records[name]=dict(original_sha256=digest(ROOT/name),
            created_utc=original.get('created_utc'),configuration=original.get('configuration'),
            seed=original.get('seed'),commit=original.get('git',{}).get('commit'),
            environment={k:v for k,v in original.get('environment',{}).items() if k!='executable'},
            sources=original.get('sources'),inputs=original.get('inputs'),outputs=original.get('outputs'))
    if '/Users/' in json.dumps(provenance_records):
        raise ValueError('Local path in portable provenance')
    record = dict(schema_version=1, scope='Frozen display inputs and outputs, no model refitting',
                  provenance=provenance_records,
                  inputs=inputs, outputs=manifest['outputs'],
                  sources={n:digest(ROOT/n) for n in SOURCES},
                  original_figure_manifest_sha256=digest(provenance),
                  exclusions=['unpublished AMP source','machine-specific historical manifests',
                              'raw third-party data','downloaded literature'])
    destination.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(destination,'w',compression=zipfile.ZIP_DEFLATED) as archive:
        for name in sorted(files): archive.write(ROOT/name,name)
        archive.writestr('paper-results.json',json.dumps(record,indent=2)+'\n')
    print(destination, digest(destination))


def rebuild(archive_path):
    with zipfile.ZipFile(archive_path) as archive:
        manifest=json.loads(archive.read('paper-results.json'))
        expected={**manifest['inputs'],**manifest['outputs']}
        if set(archive.namelist()) != {*expected,'paper-results.json'}:
            raise ValueError('Unexpected archive members')
        for name,checksum in manifest['sources'].items():
            if digest(ROOT/name)!=checksum: raise ValueError('Changed display source: '+name)
        contents={}
        for name,checksum in expected.items():
            path=Path(name)
            if path.is_absolute() or '..' in path.parts or not name.startswith('analysis/outputs/'):
                raise ValueError('Unsafe archive path')
            contents[name]=archive.read(name)
            if hashlib.sha256(contents[name]).hexdigest()!=checksum:
                raise ValueError('Changed archive result: '+name)
        for name,content in contents.items():
            path=ROOT/name
            if path.exists() and path.read_bytes()!=content:
                raise ValueError('Refusing to overwrite changed local result: '+name)
        for name,content in contents.items():
            path=ROOT/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(content)
    import paper_figures as figures
    figures.DEST.mkdir(parents=True,exist_ok=True)
    figures.style();figures.tables();figures.adaptive_example_table();figures.adaptive_highdim_table();figures.distribution_summary_tables()
    for function in (figures.simulation,figures.scaling,figures.trajectories,
                     figures.prediction,figures.adaptive,figures.riboflavin): function()
    figures.simulation('lad');figures.timing_decomposition()
    for name,checksum in manifest['outputs'].items():
        if name.endswith('.qmd') and digest(ROOT/name)!=checksum:
            raise ValueError('Regenerated table differs: '+name)
    save(capture(figures.OUTPUTS,inputs=[archive_path,*[ROOT/n for n in manifest['sources']]],
                 configuration={'scope':manifest['scope'],'all_tables_match':True}),
         OUT/'paper-archive-rebuild.provenance.json')
    print('Rebuilt all eight figures. All generated tables match the frozen archive.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['create','rebuild'])
    parser.add_argument('archive',nargs='?',type=Path,default=DEFAULT)
    args=parser.parse_args()
    if args.action=='create':create(args.archive.resolve())
    else:rebuild(args.archive.resolve())
