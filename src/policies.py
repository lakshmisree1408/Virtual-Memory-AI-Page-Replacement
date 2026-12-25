"""Demand paging: empty cache, equal-sized pages, no bypass or prefetch."""
from collections import OrderedDict, Counter

ALGORITHMS = ('FIFO', 'LRU', 'LFU', 'OPT')
DEFAULT_FRAMES = (4, 8, 16, 32, 64)


def future_positions(pages):
    """Oracle-only offline preprocessing, O(number of references)."""
    end = len(pages)
    future = [end] * end
    next_seen = {}
    for i in range(end-1, -1, -1):
        page = pages[i]
        future[i] = next_seen.get(page, end)
        next_seen[page] = i
    return future


def simulate(pages, frames, algorithm, next_positions=None):
    if not isinstance(frames, int) or isinstance(frames, bool) or frames < 1:
        raise ValueError('frames must be a positive integer')
    if algorithm not in ALGORITHMS:
        raise ValueError('algorithm must be FIFO, LRU, LFU, or OPT')
    resident = OrderedDict()
    frequencies = Counter()
    last_access = {}
    if algorithm == 'OPT':
        next_positions = future_positions(pages) if next_positions is None else next_positions
        if len(next_positions) != len(pages):
            raise ValueError('Oracle index length does not match trace')
    faults = 0
    for step, page in enumerate(pages):
        if algorithm == 'LFU':
            # Explicit variant: cumulative counts in this run, including across evictions.
            frequencies[page] += 1
            last_access[page] = step
        if page in resident:
            if algorithm == 'LRU':
                resident.move_to_end(page)
            elif algorithm == 'OPT':
                resident[page] = next_positions[step]
            continue
        faults += 1
        if len(resident) == frames:
            if algorithm in ('FIFO','LRU'):
                resident.popitem(last=False)
            elif algorithm == 'LFU':
                victim = min(resident, key=lambda p: (frequencies[p], last_access[p]))
                del resident[victim]
            else:
                victim = max(resident, key=resident.get)
                del resident[victim]
        resident[page] = next_positions[step] if algorithm == 'OPT' else None
    accesses = len(pages)
    hits = accesses-faults
    return {'algorithm':algorithm, 'frames':frames, 'total_memory_accesses':accesses,
            'page_hits':hits, 'page_faults':faults,
            'hit_rate':hits/accesses if accesses else 0.0,
            'page_fault_rate':faults/accesses if accesses else 0.0}


def compare(pages, frame_counts=DEFAULT_FRAMES):
    rows = []
    future = future_positions(pages)
    for frames in frame_counts:
        group = [simulate(pages, frames, algorithm, future if algorithm=='OPT' else None)
                 for algorithm in ALGORITHMS]
        optimal = next(r['page_faults'] for r in group if r['algorithm']=='OPT')
        assert all(r['page_faults'] >= optimal for r in group), 'A baseline cannot beat OPT'
        assert all(r['page_hits']+r['page_faults']==len(pages) for r in group)
        rows.extend(group)
    return rows
