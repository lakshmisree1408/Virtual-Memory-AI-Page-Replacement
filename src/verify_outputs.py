"""Read-only validation of every processed row and independently computed OPT."""
import csv
import heapq
import json
from pathlib import Path
from .preprocessing import records,sha256


def independent_opt(pages,frames):
    upcoming=[len(pages)]*len(pages);last={}
    for i in range(len(pages)-1,-1,-1):
        upcoming[i]=last.get(pages[i],len(pages));last[pages[i]]=i
    resident={};heap=[];faults=0
    for step,page in enumerate(pages):
        if page not in resident:
            faults+=1
            if len(resident)==frames:
                while heap:
                    negative,victim=heapq.heappop(heap)
                    if resident.get(victim)==-negative:
                        del resident[victim];break
        resident[page]=upcoming[step]
        heapq.heappush(heap,(-upcoming[step],page))
    return faults


def verify(root):
    root=Path(root)
    manifest=json.loads((root/'results/preprocessing_manifest.json').read_text())
    with (root/'results/baseline_comparison.csv').open() as f:results=list(csv.DictReader(f))
    assert len(results)==2*4*len(manifest['frame_counts'])
    verified=[]
    for t in manifest['traces']:
        name=t['trace'].lower();source=root/f'dataset/{name}.trace';processed=root/f'dataset/processed/{name}_pages.csv'
        assert sha256(source)==t['source_sha256']
        assert sha256(processed)==t['processed_sha256']
        pages=[];read_count=write_count=0;addresses=set()
        with processed.open(newline='') as f:
            reader=csv.DictReader(f)
            for step,hex_address,address,operation in records(source):
                row=next(reader)
                assert int(row['step'])==step
                assert int(row['address'],16)==int(row['address_decimal'])==address
                assert row['operation']==operation
                assert int(row['page_number'])==address//manifest['page_size_bytes']
                pages.append(int(row['page_number']));addresses.add(address)
                read_count+=operation=='R';write_count+=operation=='W'
            assert next(reader,None) is None
        assert len(pages)==t['total_memory_accesses']
        assert len(addresses)==t['unique_memory_addresses']
        assert (read_count,write_count)==(t['read_accesses'],t['write_accesses'])
        for frames in manifest['frame_counts']:
            measured=independent_opt(pages,frames)
            group=[r for r in results if r['trace']==t['trace'] and int(r['frames'])==frames]
            assert len(group)==4
            assert next(int(r['page_faults']) for r in group if r['algorithm']=='OPT')==measured
            for r in group:
                faults,hits=int(r['page_faults']),int(r['page_hits'])
                assert faults>=measured and hits+faults==len(pages)
                assert abs(float(r['hit_rate'])-hits/len(pages))<1e-12
                assert abs(float(r['page_fault_rate'])-faults/len(pages))<1e-12
            verified.append({'trace':t['trace'],'frames':frames,'independent_opt_faults':measured})
        print(f'{t["trace"]}: every processed row matches the original; all five OPT results independently verified.',flush=True)
    return verified

if __name__=='__main__':
    root=Path(__file__).resolve().parents[1]
    verified=verify(root)
    print(json.dumps(verified,indent=2))
