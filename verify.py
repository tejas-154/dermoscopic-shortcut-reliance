"""Validate a fresh snapshot. Use --rebuild to rerun in an isolated temporary directory."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent

def require(ok, message):
    if not ok:
        raise SystemExit(message)

def verify():
    manifest = {}
    for line in (ROOT / 'SHA256SUMS.txt').read_text(encoding='utf-8').splitlines():
        digest, path = line.split('  ', 1)
        file = ROOT / path
        require(file.resolve().is_relative_to(ROOT) and file.is_file(), 'Missing: ' + path)
        require(hashlib.sha256(file.read_bytes()).hexdigest() == digest, 'Changed: ' + path)
        manifest[path] = digest
    notebooks = sorted(p for p in manifest if p.endswith('.ipynb'))
    found = {p.relative_to(ROOT).as_posix() for p in ROOT.rglob('*.ipynb')
             if not {'.git', '.venv', '__pycache__'}.intersection(p.relative_to(ROOT).parts)}
    require(set(notebooks) == found, 'Unexpected notebooks: ' + str(found - set(notebooks)))
    require(len(notebooks) == 14, 'Expected 14 notebooks.')
    for path in notebooks:
        notebook = json.loads((ROOT / path).read_bytes())
        require(notebook['nbformat'] == 4, path)
        for cell in notebook['cells']:
            require(not cell.get('outputs') and not cell.get('attachments')
                    and cell.get('execution_count') is None, 'Saved notebook output in ' + path)
            require('data:image/' not in ''.join(cell['source']).lower(), 'Inline image: ' + path)
    print(f'Passed: {len(manifest)} file hashes and {len(notebooks)} clean notebooks.', flush=True)

def rebuild():
    import pandas as pd
    from PIL import Image
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        shutil.copytree(ROOT / 'data', work / 'data')
        (work / 'figures').mkdir()
        scripts = ['aggregate_natural.py', 'natural.py', 'rebuild.py']
        for path in [*scripts, 'mask_check.py']:
            shutil.copyfile(ROOT / path, work / path)
        for path in scripts:
            subprocess.run([sys.executable, path], cwd=work, check=True,
                           env=dict(os.environ, MPLBACKEND='Agg', PYTHONUTF8='1'))
        tables = ['natural_models', 'natural_strata', 'natural_tests', 'means',
                  'lack_of_fit', 'artifact_comparison', 'performance_summary']
        for name in tables:
            file = name + '.csv'
            pd.testing.assert_frame_equal(pd.read_csv(ROOT / file), pd.read_csv(work / file),
                                          check_exact=False, rtol=1e-9, atol=1e-12)
        for i in range(1, 6):
            path = Path('figures') / f'Figure{i}'
            with Image.open(work / path.with_suffix('.png')) as image:
                image.verify()
            require((work / path.with_suffix('.pdf')).read_bytes().startswith(b'%PDF-'),
                    f'Invalid PDF {i}')
        print('Passed: seven result tables matched and five PNG/PDF pairs regenerated.')
        changed = [p.name for p in sorted((work / 'figures').iterdir())
                   if p.read_bytes() != (ROOT / 'figures' / p.name).read_bytes()]
        print('Figure files with rendering or byte differences:', changed or 'none')

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rebuild', action='store_true')
    verify()
    if parser.parse_args().rebuild:
        rebuild()
