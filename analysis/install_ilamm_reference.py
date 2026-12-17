"""Install the checksum-pinned authors' I-LAMM R package, unchanged."""
import json,os,subprocess,sys
from pipeline import ROOT,OUT,capture,save,digest
from fetch_ilamm_reference import main as fetch_source


def main():
    fetch_source()
    registry=ROOT/'sources/ilamm-reference.json'
    metadata=json.loads(registry.read_text());source=ROOT/'sources/private/ilamm-reference'
    library=OUT/'r-library-ilamm';library.mkdir(parents=True,exist_ok=True)
    files=[source/'src/ILAMM.cpp',source/'src/RcppExports.cpp',source/'R/RcppExports.R']
    before={str(p.relative_to(ROOT)):digest(p) for p in files}
    env=os.environ.copy();flags=None
    if sys.platform=='darwin':
        sdk=subprocess.check_output(['xcrun','--show-sdk-path'],text=True).strip()
        compiler=subprocess.check_output(['xcrun','--find','clang++'],text=True).strip()
        rhome=ROOT.__class__(subprocess.check_output(['R','RHOME'],text=True).strip())
        flags=OUT/'ilamm-Makevars'
        lines=[]
        for standard in ('CXX','CXX11','CXX14','CXX17'):
            lines.extend([f'{standard} = {compiler} -isysroot {sdk} -isystem {sdk}/usr/include/c++/v1',f'{standard}FLAGS = -O2 -g'])
        flibs=[rhome/'lib/libgfortran.5.dylib',rhome/'lib/libquadmath.0.dylib']
        if all(p.exists() for p in flibs):lines.append('FLIBS = '+' '.join(str(p) for p in flibs)+' -lm')
        flags.write_text('\n'.join(lines)+'\n');env['R_MAKEVARS_USER']=str(flags)
    command=['R','CMD','INSTALL','--preclean','--library='+str(library),str(source)]
    completed=subprocess.run(command,cwd=ROOT,env=env,capture_output=True,text=True)
    log=OUT/'ilamm-install.log';log.write_text(completed.stdout+completed.stderr)
    if completed.returncode:raise RuntimeError('I-LAMM installation failed: '+str(log))
    if before!={str(p.relative_to(ROOT)):digest(p) for p in files}:raise RuntimeError('Author source changed during installation')
    binary=next((library/'ILAMM/libs').glob('*.so'))
    inputs=[registry,ROOT/'sources/ilamm-reference.tar.gz',*files]
    if flags is not None:inputs.append(flags)
    save(capture([binary,log],inputs=inputs,configuration=dict(commit=metadata['commit'],numerical_source_modified=False),command=command),OUT/'ilamm-install.provenance.json')
    print('Installed unchanged authors\' code:',metadata['commit'],flush=True)

if __name__=='__main__':main()
