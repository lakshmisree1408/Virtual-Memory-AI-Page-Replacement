"""Preprocess both complete traces, run all baselines, and write actual measurements."""
import argparse
import csv
import json
from pathlib import Path
from time import perf_counter
from .preprocessing import preprocess, load_pages, sha256
from .policies import compare, DEFAULT_FRAMES


def write_csv(path, rows, fields=None):
    with Path(path).open('w', newline='') as stream:
        writer=csv.DictWriter(stream, fieldnames=fields or list(rows[0]), lineterminator='\n')
        writer.writeheader(); writer.writerows(rows)


def run(root, page_size=4096, frames=DEFAULT_FRAMES):
    if page_size < 1 or not frames or any(f < 1 for f in frames):
        raise ValueError('Page size and frame counts must be positive')
    root=Path(root).resolve()
    (root/'results').mkdir(parents=True, exist_ok=True)
    manifest={'page_size_bytes':page_size, 'frame_counts':list(frames),
              'evaluation_scope':'Entire original trace, in order; empty cache at start of each run',
              'lfu_variant':'Cumulative counts across entire run, retained across eviction; LRU tie-break',
              'rate_units':'Fractions in [0, 1]; displayed percentages in Markdown report',
              'gru_implemented':False, 'traces':[], 'elapsed_seconds':None}
    all_rows=[]; started=perf_counter()
    for name in ('gcc','swim'):
        source=root/'dataset'/f'{name}.trace'
        processed=root/'dataset/processed'/f'{name}_pages.csv'
        print(f'Inspecting and preprocessing {source.name}...',flush=True)
        stats=preprocess(source,processed,page_size)
        pages=load_pages(processed,page_size)
        assert len(pages)==stats['total_memory_accesses']
        manifest['traces'].append(stats)
        print(f"{name.upper()}: {len(pages):,} requests, {stats['unique_memory_addresses']:,} unique addresses, {stats['unique_pages']:,} pages",flush=True)
        print(f'Running FIFO, LRU, LFU, OPT at {list(frames)} frames...',flush=True)
        rows=[{'trace':name.upper(),'page_size_bytes':page_size,**row} for row in compare(pages,frames)]
        write_csv(root/'results'/f'{name}_comparison.csv',rows)
        all_rows.extend(rows)
        assert sha256(source)==stats['source_sha256'], 'Original trace changed'
    write_csv(root/'results/baseline_comparison.csv',all_rows)
    stat_fields=['trace','total_memory_accesses','read_accesses','write_accesses','unique_memory_addresses','unique_pages','page_size_bytes']
    write_csv(root/'results/trace_statistics.csv',[{k:t[k] for k in stat_fields} for t in manifest['traces']])
    manifest['elapsed_seconds']=round(perf_counter()-started,3)
    (root/'results/preprocessing_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    text=['# Dataset inspection and traditional page-replacement baselines','',
          'Both entire million-reference traces are evaluated. These are full-trace results, not the test-partition results from the earlier model experiment. No GRU is implemented or used in this project.', '',
          '## Exact source format','',
          'Each original record is eight ASCII hexadecimal address digits, one space, uppercase `R` (read) or `W` (write), and an LF newline. Each complete line occupies 11 bytes. There are no headers, timestamps, or page IDs. The address is parsed in base 16.', '',
          f'Conversion: `page_number = int(address, 16) // {page_size}`. Processed step numbers start at 1 and preserve every access in original order. Original traces are unchanged.', '',
          '## Dataset statistics','',
          '| Trace | Memory accesses | Reads | Writes | Unique addresses | Unique pages |',
          '|---|---:|---:|---:|---:|---:|']
    for t in manifest['traces']:
        text.append('| '+ ' | '.join([t['trace']]+[f"{t[k]:,}" for k in stat_fields[1:-1]])+' |')
    text+=['','## Processed examples','']
    for t in manifest['traces']:
        text+=['**'+t['trace']+'**','', '| Step | Hex address | Decimal address | Page number | Operation |','|---:|---|---:|---:|---|']
        for r in t['first_records'][:3]:
            text.append(f"| {r['step']} | {r['address']} | {r['address_decimal']} | {r['page_number']} | {r['operation']} |")
        text+=['']
    text+=['## Measured comparisons','', '| Trace | Frames | Algorithm | Hits | Faults | Hit rate | Fault rate |','|---|---:|---|---:|---:|---:|---:|']
    for r in all_rows:
        text.append(f"| {r['trace']} | {r['frames']} | {r['algorithm']} | {r['page_hits']:,} | {r['page_faults']:,} | {r['hit_rate']:.4%} | {r['page_fault_rate']:.4%} |")
    text+=['', '## Definitions and verification','',
           '- All runs use equal-size pages, initially empty caches, allocation on every fault, and no bypass or prefetch.',
           '- FIFO evicts oldest insertion; hits do not reorder. LRU evicts oldest last access.',
           '- LFU uses cumulative reference counts across the complete run, retained across eviction, with an LRU tie-break. Other LFU variants can give different results.',
           '- OPT evicts the resident page with the farthest next access; pages never used again have infinite priority. It is an offline theoretical oracle.',
           '- Hits + faults = total accesses. Rates in CSV are fractions, computed using total accesses. R and W both count as requests; writeback costs are outside this comparison.',
           '- All processed rows are re-read and checked against the page-size formula and consecutive step numbering before simulation.',
           '- Source SHA-256 hashes are checked before and after processing and simulation. See `preprocessing_manifest.json`.',
           '- Oracle lower bounds are checked for every frame count. The test suite independently checks OPT with exhaustive small examples.', '',
           f"Completed in {manifest['elapsed_seconds']} seconds on this machine."]
    (root/'results/REPORT.md').write_text('\n'.join(text)+'\n')
    print(f'Wrote {len(all_rows)} measured comparisons to {root / "results/baseline_comparison.csv"}',flush=True)
    return manifest,all_rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument('--page-size',type=int,default=4096)
    parser.add_argument('--frames',nargs='+',type=int,default=list(DEFAULT_FRAMES))
    args=parser.parse_args()
    if args.page_size<1 or any(f<1 for f in args.frames):parser.error('Page size and frame counts must be positive')
    run(args.root,args.page_size,tuple(dict.fromkeys(args.frames)))

if __name__=='__main__': main()
