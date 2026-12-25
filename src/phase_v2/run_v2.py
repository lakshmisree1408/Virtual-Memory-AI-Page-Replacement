import hashlib,json
from pathlib import Path
from .train_v2 import fit
from .evaluate_v2 import evaluate

EXPECTED='89a29a6c58c530e8026b97f92b7119030f8ccded440c224fe1e3786a3dd854fe'
def verify(root):
    root=Path(root);actual=hashlib.sha256((root/'models/gru_reuse.pt').read_bytes()).hexdigest()
    if actual!=EXPECTED:raise RuntimeError(f'Frozen Original GRU checksum mismatch: {actual}')
    for p in ('baseline_snapshot/baseline_manifest.json','results/phase2/ai_comparison.csv','diagnostics/results/diagnostic_summary.csv'):
        if not (root/p).exists():raise RuntimeError(f'Missing frozen baseline artifact: {p}')
    return actual
def main(root,epochs=12):
    root=Path(root);before=verify(root);model,config=fit(root,epochs=epochs);comparison,agreement=evaluate(root);after=verify(root)
    (root/'results_v2/integrity_v2.json').write_text(json.dumps({'original_before':before,'original_after':after,'unchanged':before==after},indent=2)+'\n')
    print(json.dumps({'original_checksum':after,'v2_checksum':config['gru_v2_sha256'],'rows':len(comparison)},indent=2))
if __name__=='__main__':
    import argparse;p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--epochs',type=int,default=12);a=p.parse_args();main(a.root,a.epochs)
