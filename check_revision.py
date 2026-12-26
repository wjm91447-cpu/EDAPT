# Public verification entry point. Frozen files in revision/ are never overwritten.
from pathlib import Path
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
DIGEST = '88c8c02bfd6e2a2e819359608da79995e4fd25aa76a39bdd811762ae45379a7d'


def compare(reference, actual, path=''):
    if isinstance(reference, dict):
        if set(reference) != set(actual):
            raise ValueError(f'Keys differ at {path}')
        for key, value in reference.items():
            if key == 'alg1_timings':
                # CPU timings vary. Dimensions and sensitive counts must agree.
                for task, row in value.items():
                    for field in row:
                        if not field.endswith('_ms'):
                            compare(row[field], actual[key][task][field], path+'/'+task+'/'+field)
            elif key != 'archive' or not isinstance(value, str):
                compare(value, actual[key], path+'/'+key)
    elif isinstance(reference, list):
        if len(reference)!=len(actual):
            raise ValueError(f'Length mismatch at {path}')
        for i, value in enumerate(reference):
            compare(value, actual[i], path+'/'+str(i))
    elif isinstance(reference, (int,float)):
        if not math.isclose(reference, actual, abs_tol=1e-9, rel_tol=1e-10):
            raise ValueError(f'{path}: expected {reference}, observed {actual}')
    elif reference != actual:
        raise ValueError(f'{path}: expected {reference}, observed {actual}')


def main(archive):
    digest = hashlib.sha256()
    with archive.open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    if digest.hexdigest() != DIGEST:
        raise ValueError('Expected the unmodified EDAPT_Code_and_Data.zip v1.0.0')
    jobs = [('verify_nodes','pids_summary'), ('intermediate_points','intermediate_points'),
            ('extended_controls','extended'), ('ablation_checks','checks'),
            ('test_protocol',None), ('paper_19p_controls','paper_19p_controls'),
            ('module_audit','module_audit'), ('check_trace_masks',None),
            ('check_rounding',None)]
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        output = root / 'revision'
        for name in ('revision','analysis'):
            shutil.copytree(HERE/name, root/name, ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
        for script, report in jobs:
            if report:
                dest = output/(report+'.json')
                dest.unlink(missing_ok=True)
            task = subprocess.run([sys.executable, str(output/(script+'.py')), str(archive)],
                                  env={**os.environ,'PYTHONOPTIMIZE':'0'}, cwd=root,
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            if task.returncode:
                sys.stdout.buffer.write(task.stdout)
                raise SystemExit(task.returncode)
            if report:
                compare(json.loads((HERE/'revision'/dest.name).read_text(encoding='utf8')),
                        json.loads(dest.read_text(encoding='utf8')), report)
            print(f'PASS  {script}', flush=True)
    print('Verified stored scores and diagnostics. Native inference is a separate step.')


if __name__ == '__main__':
    if len(sys.argv)!=2:
        raise SystemExit('Usage: python check_revision.py EDAPT_Code_and_Data.zip')
    main(Path(sys.argv[1]).resolve())
