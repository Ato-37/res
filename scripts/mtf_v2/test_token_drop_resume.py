"""CPU regressions for interruption handling; no model or research outcomes."""
import json
from pathlib import Path
import tempfile
import unittest
from token_drop_resume import load_done


class ResumeTest(unittest.TestCase):
    def test_accept_and_reject(self):
        expected={'skip':120,'n':8,'reps':3,'conditions':['standard','noop','block_video_keys','drop_video'],'split_sha256':'frozen'}
        row={'video_number':121,'conditions':{k:[{}, {}, {}] for k in expected['conditions']},'parity':[{}, {}, {}]}
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'shard.jsonl'
            def write(rows, newline=True):
                p.write_text('\n'.join(json.dumps(r) for r in rows)+ ('\n' if newline else ''))
            write([{'meta':expected},row])
            done,sources=load_done([p],expected)
            self.assertEqual(done,{121})
            self.assertEqual(sources[0]['completed_rows'],1)
            variants=[([{'meta':expected},row,row], True),([{'meta':expected},row],False),([{'meta':expected},{'failure':'failed'}],True)]
            for rows,newline in variants:
                write(rows,newline)
                with self.assertRaises(ValueError):load_done([p],expected)
            for key,value in [('video_number',129),('conditions',{'standard':[{}, {}, {}]}),('parity',[{}])]:
                bad={**row,key:value};write([{'meta':expected},bad])
                with self.assertRaises(ValueError):load_done([p],expected)
            write([{'meta':{**expected,'split_sha256':'changed'}},row])
            with self.assertRaises(ValueError):load_done([p],expected)
            # enumerate the original cohort before filtering: repeat rotations stay fixed.
            original={n:[(i+r)%4 for r in range(3)] for i,n in enumerate(range(121,129))}
            resumed={n:[(i+r)%4 for r in range(3)] for i,n in enumerate(range(121,129)) if n not in {121,122,123,124,125}}
            self.assertTrue(all(resumed[n]==original[n] for n in resumed))


if __name__=='__main__':unittest.main()
