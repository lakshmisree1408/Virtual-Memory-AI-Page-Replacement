import csv,itertools,tempfile,unittest
from functools import lru_cache
from pathlib import Path
from src.preprocessing import preprocess,load_pages,sha256
from src.policies import simulate,compare

class BaselineTests(unittest.TestCase):
    def test_known_reference_string(self):
        pages=[7,0,1,2,0,3,0,4,2,3,0,3,2]
        for policy,faults in {'FIFO':10,'LRU':9,'OPT':7}.items():
            r=simulate(pages,3,policy)
            self.assertEqual(r['page_faults'],faults)
            self.assertEqual(r['page_hits'],len(pages)-faults)

    def test_fifo_belady_anomaly(self):
        pages=[1,2,3,4,1,2,5,1,2,3,4,5]
        self.assertEqual(simulate(pages,3,'FIFO')['page_faults'],9)
        self.assertEqual(simulate(pages,4,'FIFO')['page_faults'],10)

    def test_lfu_frequency_and_lru_ties(self):
        self.assertEqual(simulate(list('AABCA'),2,'LFU')['page_faults'],3)
        self.assertEqual(simulate(list('ABCB'),2,'LFU')['page_faults'],3)

    def test_opt_against_exhaustive_solver(self):
        @lru_cache(None)
        def brute(sequence,cache,frames):
            if not sequence:return 0
            p,tail=sequence[0],sequence[1:]
            if p in cache:return brute(tail,cache,frames)
            if len(cache)<frames:return 1+brute(tail,tuple(sorted(cache+(p,))),frames)
            return 1+min(brute(tail,tuple(sorted(tuple(x for x in cache if x!=v)+(p,))),frames) for v in cache)
        for pages in itertools.product(range(3),repeat=6):
            for frames in (1,2,3):
                self.assertEqual(simulate(pages,frames,'OPT')['page_faults'],brute(pages,(),frames))

    def test_empty_repeated_and_capacity(self):
        for a in ('FIFO','LRU','LFU','OPT'):
            self.assertEqual(simulate([],4,a)['page_faults'],0)
            self.assertEqual(simulate([9]*100,4,a)['page_faults'],1)
            self.assertEqual(simulate([1,2,3]*5,4,a)['page_faults'],3)
            self.assertEqual(simulate([1,2,1,2],1,a)['page_faults'],4)

    def test_comparison_rates_and_oracle(self):
        rows=compare([0,1,2,3,2,1,4,0,5,1,5],(1,2,4,8))
        self.assertEqual(len(rows),16)
        for r in rows:
            self.assertEqual(r['page_hits']+r['page_faults'],11)
            self.assertAlmostEqual(r['hit_rate']+r['page_fault_rate'],1)
            self.assertAlmostEqual(r['page_fault_rate'],r['page_faults']/11)

    def test_input_validation(self):
        for frames in (0,-1,1.5,True):
            with self.assertRaises(ValueError):simulate([1],frames,'FIFO')
        with self.assertRaises(ValueError):simulate([1],4,'GRU')
        with self.assertRaises(ValueError):simulate([1,2],4,'OPT',[3])

    def test_hex_conversion_and_preservation(self):
        with tempfile.TemporaryDirectory() as d:
            source=Path(d)/'gcc.trace';output=Path(d)/'gcc_pages.csv'
            original=b'00001000 R\n00001fff W\n00002000 R\n00001000 R\n'
            source.write_bytes(original)
            stats=preprocess(source,output)
            self.assertEqual(source.read_bytes(),original)
            self.assertEqual(stats['read_accesses'],3);self.assertEqual(stats['write_accesses'],1)
            self.assertEqual(stats['unique_memory_addresses'],3);self.assertEqual(stats['unique_pages'],2)
            self.assertEqual(load_pages(output),[1,1,2,1])
            with output.open() as f:rows=list(csv.DictReader(f))
            self.assertEqual(rows[0],{'step':'1','address':'0x00001000','address_decimal':'4096','page_number':'1','operation':'R'})
            preprocess(source,output,8192)
            self.assertEqual(load_pages(output,8192),[0,0,1,0])

    def test_malformed_trace_not_skipped(self):
        with tempfile.TemporaryDirectory() as d:
            source=Path(d)/'gcc.trace';output=Path(d)/'gcc_pages.csv'
            source.write_text('00001000 R\n00001000 Q\n')
            before=sha256(source)
            with self.assertRaisesRegex(ValueError,'line 2'):preprocess(source,output)
            self.assertEqual(sha256(source),before)
            self.assertFalse(output.exists())
            with self.assertRaises(ValueError):preprocess(source,source)

    def test_processed_tampering_detected(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'p.csv'
            p.write_text('step,address,address_decimal,page_number,operation\n1,0x00001000,4096,5,R\n')
            with self.assertRaises(ValueError):load_pages(p)

if __name__=='__main__':unittest.main()
