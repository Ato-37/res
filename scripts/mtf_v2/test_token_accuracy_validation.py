"""Synthetic structural regressions; no experiment outputs are read."""
import copy,json,tempfile,unittest
from pathlib import Path
import token_accuracy_validation as v

class ValidationTest(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)
        self.new=self.root/'new';self.old=self.root/'old';self.new.mkdir();self.old.mkdir();self.split=self.root/'split.json'
        tasks={}
        for short,task,names in v.TASKS:
            n=134 if short=='AA' else 86;cohort=[f'synthetic_{short}_{i}' for i in range(n)];tasks[task]={'test':cohort}
            old_meta={'task':task,'split_sha256':'temporary','readout':'fp32_lm_head','pair':'q2l:Action Antonym'}
            old_rows=[{'video':name,'base_margin':1.0,'gold_index':0,'n_options':2} for name in cohort]
            for i,name in enumerate(names):self.write(self.old/name,old_meta,old_rows if i==0 else [])
            new_meta={'script':'flow_token_drop_accuracy','task':task,'part':'test','skip':0,'n':n,'conditions':v.CONDITIONS,'first_pruned_layer_zero_based':20,'frames':8,'pooling':[8,12,12],'precision':'bf16 model / fp32 lm_head','cache':False,'seed':0,'split_sha256':'temporary','torch':'fixed','transformers':'fixed','gpu':'synthetic','model_config_sha256':'a','model_index_sha256':'b','model_utils_sha256':'c','script_sha256':'d'}
            rows=[]
            for i,name in enumerate(cohort):
                values={c:{'seconds':1.0,'margin':1.0,'answer_index':0,'option_logits':[1.0,0.0],'peak_allocated_mib':1000.0} for c in v.CONDITIONS}
                off=i%3;rows.append({'video':name,'gold_index':0,'n_options':2,'tokens_before':1259,'tokens_after':107,'order':v.CONDITIONS[off:]+v.CONDITIONS[:off],'conditions':values})
            self.write(self.new/f'drop_{short}_synthetic.jsonl',new_meta,rows)
        self.split.write_text(json.dumps({'tasks':tasks}));self.old_sha=v.SPLIT_SHA;v.SPLIT_SHA=v.digest(self.split);self.addCleanup(setattr,v,'SPLIT_SHA',self.old_sha)
        for p in list(self.old.glob('*.jsonl'))+list(self.new.glob('*.jsonl')):
            m,rows=v.read_strict(p);m['split_sha256']=v.SPLIT_SHA;self.write(p,m,rows)
    def write(self,p,m,rows):p.write_text('\n'.join(json.dumps(r) for r in [{'meta':m}]+rows)+'\n')
    def load(self):return v.load_complete(self.new,self.old,self.split)
    def test_complete(self):self.assertEqual(sum(len(x['new']) for x in self.load().values()),220)
    def test_incomplete(self):
        p=self.new/'drop_ST_synthetic.jsonl';m,r=v.read_strict(p);self.write(p,m,r[:-1])
        with self.assertRaises(ValueError):self.load()
    def test_old_duplicate(self):
        p=self.old/'q2l_ST_resume20261204.jsonl';m,r=v.read_strict(p);self.write(p,m,r+[r[0]])
        with self.assertRaises(ValueError):self.load()
    def test_bad_rows(self):
        p=self.new/'drop_AA_synthetic.jsonl';m,original=v.read_strict(p)
        for bad in ('duplicate','nonfinite','wrong_answer','wrong_order','failure','metadata'):
            rows=copy.deepcopy(original);meta=copy.deepcopy(m)
            if bad=='duplicate':rows.append(rows[0])
            elif bad=='nonfinite':rows[0]['conditions']['standard']['margin']=float('nan')
            elif bad=='wrong_answer':rows[0]['conditions']['standard']['answer_index']=1
            elif bad=='wrong_order':rows[0]['order']=list(reversed(rows[0]['order']))
            elif bad=='failure':rows.append({'failure':'synthetic failure'})
            elif bad=='metadata':meta['precision']='bf16'
            self.write(p,meta,rows)
            with self.subTest(bad=bad),self.assertRaises(ValueError):self.load()
    def test_changed_reference_bytes(self):
        with self.assertRaises(ValueError):v.load_complete(self.new,self.old,self.split,reference_hashes={})
    def test_common_offset_is_not_margin_error(self):
        row={'conditions':{'block_video_keys':{'margin':1.0,'answer_index':0,'option_logits':[1.0,0.0]},'drop_video':{'margin':1.0,'answer_index':0,'option_logits':[1.03,.03]}}}
        result=v.numerical_consistency([row]);self.assertEqual(result['n_margin_abs_error_over_0_02'],0);self.assertEqual(result['n_option_logit_abs_diff_over_0_02_diagnostic'],1)

if __name__=='__main__':unittest.main()
