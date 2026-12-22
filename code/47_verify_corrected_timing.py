"""Verify corrected timing records on a temporary copy without GPU inference."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def verify(folder):
    folder = folder.resolve()
    original = json.loads((folder / 'verification.json').read_text())
    if not original.get('passed'):
        raise ValueError('Archived timing check did not pass')
    for relative, expected in original['files'].items():
        path = (folder / relative).resolve()
        if not path.is_relative_to(folder) or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f'Archived timing file differs: {relative}')
    spec = importlib.util.spec_from_file_location('timing_saved_verifier', ROOT / 'code/45_verify_metric_timing.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    with tempfile.TemporaryDirectory(prefix='corrected-timing-review-') as temporary:
        scratch = Path(temporary) / 'run'
        source_root = Path(temporary) / 'source'
        identity = json.loads((folder / 'global/identity.json').read_text())
        for name, expected in identity['code_sha256'].items():
            if Path(name).name != name:
                raise ValueError('Invalid recorded source name')
            source = ROOT / 'code' / name
            canonical = lambda p: hashlib.sha256(p.read_bytes().replace(b'\r\n', b'\n')).hexdigest()
            if not source.is_file() or canonical(source) != expected:
                source = ROOT / 'docs/historical_source' / (name + '.txt')
            if not source.is_file() or canonical(source) != expected:
                source = folder / 'source_snapshot' / name
            if not source.is_file() or canonical(source) != expected:
                raise ValueError(f'Recorded source version is unavailable: {name}')
            dest = source_root / 'code' / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, dest)
        for name in ('controls/pilot_masks/smoke_frames.json', 'controls/metric_timing_v1/PROTOCOL.md'):
            dest = source_root / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, dest)
        module.ROOT = source_root
        for relative in original['files']:
            dest = scratch / relative
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(folder / relative, dest)
        checked = module.verify(scratch)
    if checked['measured_rows'] != 24 or checked['warmups'] != 2:
        raise ValueError('Unexpected timing sample')
    print('PASS: original receipts and recorded source versions preserved; 24 measured calls and two warmups verified without inference')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=ROOT / 'results/pipeline_timing_corrected_v1')
    verify(parser.parse_args().run)
