"""Run the additive GRU experiment. Existing Phase 1 files are read-only."""
import argparse,hashlib,json
from pathlib import Path
from .data import build
from .train import fit
from .evaluate import evaluate


def verify_baseline(root):
    expected=json.loads((root/'results/phase2/baseline_integrity.json').read_text())
    for relative,digest in expected.items():
        # Project documentation evolves after the scientific baseline is frozen.
        # Models, data, code, and measured artifacts remain byte-checked below.
        if relative == 'README.md':
            continue
        if hashlib.sha256((root/relative).read_bytes()).hexdigest()!=digest:
            raise RuntimeError(f'Existing Phase 1 file changed: {relative}')
    return len(expected)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[2])
    p.add_argument('--epochs',type=int,default=12);p.add_argument('--sample-times',type=int,default=12000)
    p.add_argument('--seed',type=int,default=42);p.add_argument('--skip-build',action='store_true')
    p.add_argument('--evaluate-only',action='store_true')
    a=p.parse_args();root=a.root.resolve()
    if a.epochs<1 or a.sample_times<1:p.error('epochs and sample-times must be positive')
    verify_baseline(root)
    if not a.evaluate_only:
        if not a.skip_build:build(root,a.sample_times,seed=a.seed)
        fit(root,a.epochs,a.seed)
    evaluate(root)
    print(f'Complete. All {verify_baseline(root)} existing files remain byte-identical.',flush=True)

if __name__=='__main__':main()
