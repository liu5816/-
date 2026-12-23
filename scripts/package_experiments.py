"""Package verified code, measurements and figures for team handoff."""
import json
from pathlib import Path
import sys
from zipfile import ZipFile, ZIP_DEFLATED
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.experiment_io import ROOT,load_results,read_json,file_digest,write_json

def main():
    result=ROOT/'results'; data=load_results(result)
    check=read_json(result/'metrics/verification.json')
    if check['status']!='passed' or check['run_id']!=data['manifest']['run_id']:
        raise ValueError('Complete verified results required')
    files=[]
    for folder in ['src','tests','configs']:
        files.extend(p for p in (ROOT/folder).rglob('*') if p.suffix in ['.py','.yaml'])
    for name in ['__init__.py','experiment_io.py','run_all_experiments.py',
                 'generate_figures.py','verify_results.py','build_results_index.py',
                 'package_experiments.py','python_local.ps1','test_local.py','finalize_experiments.ps1']:
        files.append(ROOT/'scripts'/name)
    files.extend(ROOT/p for p in ['requirements.txt','docs/BRANCH3.md','docs/VALIDATION.md','docs/INTERFACE_SPEC.md'])
    for folder in ['metrics','tables','figures','arrays','checkpoints']:
        files.extend(p for p in (result/folder).rglob('*') if p.is_file())
    files.append(result/'index.html')
    files=sorted(set(files))
    inventory={str(p.relative_to(ROOT)).replace('\\','/'):file_digest(p) for p in files}
    destination=ROOT/'deliverables'; destination.mkdir(exist_ok=True)
    target=destination/'分支3_实验数据与图表.zip'
    with ZipFile(target,'w',compression=ZIP_DEFLATED,compresslevel=6) as archive:
        archive.comment=data['manifest']['run_id'].encode()
        for p in files: archive.write(p,p.relative_to(ROOT))
        archive.writestr('package_manifest.json',json.dumps({'run_id':data['manifest']['run_id'],
            'scope':'experiments, measurements and figures; report excluded','sha256':inventory},ensure_ascii=False,indent=2))
    with ZipFile(target) as archive:
        assert archive.testzip() is None
    write_json(target.with_suffix('.json'),{'run_id':data['manifest']['run_id'],
        'sha256':file_digest(target),'bytes':target.stat().st_size,'files':len(files)+1})
    print(f'Packaged {len(files)+1} files, {target.stat().st_size/1024**2:.1f} MiB: {target}')

if __name__=='__main__':main()
