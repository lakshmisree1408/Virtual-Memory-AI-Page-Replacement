"""Lossless address parsing and auditable page conversion (standard library only)."""
import csv
import hashlib
import re
from pathlib import Path

RECORD = re.compile(rb'([0-9a-fA-F]{8}) ([RW])\n?')
COLUMNS = ['step', 'address', 'address_decimal', 'page_number', 'operation']


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def records(path):
    """Yield all records in original order. Reject malformed rows, never skip them."""
    with Path(path).open('rb') as stream:
        for step, raw in enumerate(stream, 1):
            match = RECORD.fullmatch(raw)
            if match is None:
                raise ValueError(f'{Path(path).name}: invalid address/RW format at line {step}')
            yield step, match[1].decode('ascii'), int(match[1], 16), match[2].decode('ascii')


def preprocess(source, destination, page_size=4096):
    if not isinstance(page_size, int) or isinstance(page_size, bool) or page_size <= 0:
        raise ValueError('page_size must be a positive integer number of bytes')
    source, destination = Path(source), Path(destination)
    if source.resolve() == destination.resolve():
        raise ValueError('Processed output must not overwrite its source')
    before = sha256(source)
    addresses, pages = set(), set()
    reads = writes = total = 0
    first = []
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix('.csv.tmp')
    try:
        with temporary.open('w', newline='') as stream:
            writer = csv.writer(stream, lineterminator='\n')
            writer.writerow(COLUMNS)
            for step, address_hex, address, operation in records(source):
                page = address // page_size
                writer.writerow([step, '0x'+address_hex.lower(), address, page, operation])
                total += 1
                reads += operation == 'R'
                writes += operation == 'W'
                addresses.add(address); pages.add(page)
                if len(first) < 5:
                    first.append({'step':step, 'address':'0x'+address_hex.lower(),
                                  'address_decimal':address, 'page_number':page, 'operation':operation})
        if total == 0:
            raise ValueError(f'{source.name}: empty trace')
        if sha256(source) != before:
            raise RuntimeError('Source changed during preprocessing')
        temporary.replace(destination)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return {'trace':source.stem.upper(), 'total_memory_accesses':total,
            'read_accesses':reads, 'write_accesses':writes,
            'unique_memory_addresses':len(addresses), 'unique_pages':len(pages),
            'page_size_bytes':page_size, 'source_sha256':before,
            'processed_sha256':sha256(destination), 'first_records':first,
            'format':'8 hexadecimal address digits, ASCII space, R/W, LF newline',
            'step_numbering':'1-based; source order preserved',
            'csv_address_encoding':'0x-prefixed hexadecimal; address_decimal also provided'}


def load_pages(path, page_size=4096):
    """Read processed rows and validate every conversion and sequential step."""
    pages = []
    with Path(path).open(newline='') as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != COLUMNS:
            raise ValueError('Unexpected processed CSV columns')
        for expected_step, row in enumerate(reader, 1):
            address = int(row['address'], 16)
            page = int(row['page_number'])
            if (int(row['step']) != expected_step or int(row['address_decimal']) != address
                    or page != address // page_size or row['operation'] not in ('R','W')):
                raise ValueError(f'Invalid processed CSV record {expected_step}')
            pages.append(page)
    return pages
