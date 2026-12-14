import csv
import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
from rdkit import rdBase
import preprocess
from benchmark_io import chemistry, endpoint, prediction_record, tokens, jsonl
from benchmark_prepare import prepare
from benchmark_binarize import encode
from benchmark_score import score
from utils.data_utils import canonicalize_smiles, get_graph_features_from_smi, load_vocab, make_vocab, tokenize_smiles


def csv_file(path, pairs):
    with open(path,'w') as f:
        w=csv.DictWriter(f,fieldnames=['sample_id','R_unmapped_smiles','P_unmapped_smiles']);w.writeheader()
        for i,(r,p) in enumerate(pairs):w.writerow({'sample_id':str(i),'R_unmapped_smiles':r,'P_unmapped_smiles':p})


class Contracts(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.p=Path(self.tmp.name)
        self.v={'_PAD':0,'_UNK':1,'_SOS':2,'_EOS':3,'C':4,'O':5}
        self.adapter=chemistry(rdBase.rdkitVersion)
    def tearDown(self): self.tmp.cleanup()
    def test_missing_vocab_never_falls_back(self):
        with self.assertRaises(FileNotFoundError):load_vocab(str(self.p/'absent'))
    def test_native_preprocess_vocab_is_train_only(self):
        for split,text in [('train','C C'),('val','N'),('test','O')]:
            (self.p/split).write_text(text+'\n')
        args=preprocess.get_preprocess_parser().parse_args([
            '--model=g2s_series_rel','--representation_start=smiles','--representation_end=smiles',
            '--train_src='+str(self.p/'train'),'--train_tgt='+str(self.p/'train'),
            '--val_src='+str(self.p/'val'),'--val_tgt='+str(self.p/'val'),
            '--test_src='+str(self.p/'test'),'--test_tgt='+str(self.p/'test'),
            '--preprocess_output_path='+str(self.p/'native'),'--make_vocab_only'])
        with self.assertRaises(SystemExit):preprocess.preprocess_main(args)
        v=load_vocab(str(self.p/'native/vocab_smiles.txt'))
        self.assertIn('C',v);self.assertNotIn('N',v);self.assertNotIn('O',v)
    def test_duplicate_vocab_rejected(self):
        f=self.p/'v';f.write_text('_PAD\n_UNK\n_SOS\n_EOS\nC\nC\n')
        with self.assertRaises(ValueError):load_vocab(str(f))
    def test_no_silent_truncation(self):
        with self.assertRaises(ValueError):preprocess.get_token_ids(['C']*4,self.v,4)
        self.assertEqual(preprocess.get_token_ids(['C']*3,self.v,4),([4,4,4,3],4))
    def test_oov_is_explicit(self):
        with self.assertRaises(KeyError):preprocess.get_token_ids(['N'],self.v,4)
    def test_empty_source_both_paths(self):
        preprocess.G_vocab=self.v
        with self.assertRaises(ValueError):preprocess.get_seq_features_from_line((0,'','C',4,4))
        with self.assertRaises(ValueError):get_graph_features_from_smi((0,'',False))
    def test_invalid_graph_rejected(self):
        with self.assertRaises(ValueError):get_graph_features_from_smi((0,'not_smiles',False))
    def test_small_endpoint_not_CC(self):
        self.assertEqual(canonicalize_smiles('[Na+]'),'[Na+]')
        self.assertEqual(canonicalize_smiles('O'),'O')
    def test_zero_edge_shapes(self):
        for s in ['[Na+]','[CH3].[CH3]','[Na+].[Cl-]']:
            f=get_graph_features_from_smi((0,s,False));self.assertEqual(f[6].shape,(0,11));self.assertEqual(f[9].shape,(0,11))
    def test_mismatched_rows_and_empty_true_target(self):
        preprocess.G_vocab=self.v
        src=self.p/'s';tgt=self.p/'t';src.write_text('C C\nC C\n');tgt.write_text('C C\n')
        with self.assertRaises(ValueError):preprocess.binarize_g2s(str(src),str(tgt),'x',str(self.p),8,8)
        src.write_text('C C\n');tgt.write_text('\n')
        with self.assertRaises(ValueError):preprocess.binarize_g2s(str(src),str(tgt),'x',str(self.p),8,8)
    def test_dummy_is_explicit_EOS_only(self):
        preprocess.G_vocab=self.v;src=self.p/'s';tgt=self.p/'t';src.write_text('C C\n');tgt.write_text('\n')
        preprocess.binarize_g2s(str(src),str(tgt),'x',str(self.p),8,1,allow_dummy_target=True)
        with np.load(self.p/'x.npz') as d:self.assertEqual(d['tgt_token_ids'].tolist(),[[3]])
    def test_eos_and_length_boundary(self):
        vs=list(self.v)
        self.assertEqual(prediction_record([4,4,5],-1,vs,3,3)['raw_smiles'],'CCO')
        c=prediction_record([4,4,3],-1,vs,3,3);self.assertEqual(c['raw_smiles'],'CC');self.assertTrue(c['ended_with_eos'])
        self.assertEqual(prediction_record([],float('nan'),vs,3,3)['score'],None)
        self.assertFalse(prediction_record([99],0,vs,3,3)['valid_token_ids'])
    def test_complete_graph_identity(self):
        key=lambda s:endpoint(self.adapter,s)[1]
        self.assertEqual(key('CC'),key('[CH3][CH3]'))
        self.assertNotEqual(key('C.C'),key('C'))
        self.assertEqual(key('O.C'),key('C.O'))
        self.assertNotEqual(key('[13CH4]'),key('C'))
        self.assertNotEqual(key('[CH3]'),key('C'))
        self.assertNotEqual(key('[NH4+]'),key('N'))
        with self.assertRaises(ValueError):key('')
    def test_tokenizer_matches_upstream(self):
        for s in ['CC','[13CH3].[CH3]','[Na+].[Cl-]','C1=CC=CC=C1']:
            self.assertEqual(' '.join(tokens(s)),tokenize_smiles(s))
    def fixture(self):
        for split,rows in {'train':[('CC','CO'),('CC','CC')],'val':[('O','CC'),('O','CO')],'test':[('[Na+]','CC')]}.items():csv_file(self.p/(split+'.csv'),rows)
        out=self.p/'export'
        prepare({s:self.p/(s+'.csv') for s in ['train','val','test']},out,rdBase.rdkitVersion,64,64)
        return out
    def test_train_vocab_queries_and_oov_preservation(self):
        out=self.fixture();v=load_vocab(str(out/'vocab_smiles.txt'));self.assertNotIn('[Na+]',v)
        self.assertEqual(len(list(jsonl(out/'val-queries.jsonl'))),1)
        self.assertEqual(len(next(jsonl(out/'val-gold.jsonl'))['P']),2)
        encode(out,'val',self.p/'valbin',queries=True)
        with np.load(self.p/'valbin/queries.npz') as d:self.assertTrue(np.all(d['tgt_token_ids']==v['_EOS']))
        encode(out,'test',self.p/'testbin',queries=True)
        self.assertEqual(next(jsonl(self.p/'testbin/query_status.jsonl'))['status'],'unencodable')
        self.assertEqual(len(list(jsonl(out/'test-gold.jsonl'))),1)
        self.assertFalse((self.p/'testbin/queries.npz').exists())
        encode(out,'test',self.p/'testunk',queries=True,allow_source_unk=True)
        self.assertTrue((self.p/'testunk/queries.npz').exists())
    def test_changed_export_rejected(self):
        out=self.fixture();(out/'src-train.txt').write_text('C C\n')
        with self.assertRaises(ValueError):encode(out,'train',self.p/'bin')
    def test_cross_split_query_leak_rejected(self):
        csv_file(self.p/'tr',[('CC','O')]);csv_file(self.p/'va',[('CC','N')])
        with self.assertRaises(ValueError):prepare({'train':self.p/'tr','val':self.p/'va'},self.p/'out',rdBase.rdkitVersion)
        self.assertFalse((self.p/'out/READY').exists())
    def test_empty_endpoint_and_train_overlength_fail(self):
        csv_file(self.p/'tr',[('','CC')])
        with self.assertRaises(ValueError):prepare({'train':self.p/'tr'},self.p/'bad',rdBase.rdkitVersion)
        self.assertTrue((self.p/'bad/failure.json').exists())
        csv_file(self.p/'tr',[('CCC','CC')])
        with self.assertRaises(ValueError):prepare({'train':self.p/'tr'},self.p/'long',rdBase.rdkitVersion,2,2)
    def test_training_P_cannot_be_heldout_query(self):
        csv_file(self.p/'tr',[('CC','O')]);csv_file(self.p/'va',[('O','N')])
        with self.assertRaises(ValueError):prepare({'train':self.p/'tr','val':self.p/'va'},self.p/'out',rdBase.rdkitVersion)
    def test_multilabel_CC_duplicates_invalid_and_missing(self):
        gold=self.p/'gold';pred=self.p/'pred'
        gold.write_text(json.dumps({'query_id':'q1','P':['CC','CO']})+'\n'+json.dumps({'query_id':'q2','P':['CC.O']})+'\n')
        cs=[]
        for i,(s,eos) in enumerate([('CC',True),('[CH3][CH3]',True),('invalid',True),('CO',True),('CO',False)],1):
            cs.append({'raw_rank':i,'raw_smiles':s,'ended_with_eos':eos,'score':-i})
        pred.write_text(json.dumps({'query_id':'q1','candidates':cs})+'\n')
        r=score(gold,pred,self.p/'score',rdBase.rdkitVersion,(1,2),5)
        self.assertEqual(r['metrics']['1']['MacroRecall'],.25)
        self.assertAlmostEqual(r['metrics']['2']['MicroRecall'],2/3)
        self.assertEqual(r['metrics']['2']['Hit'],.5)
        self.assertEqual(r['counts']['missing_queries'],1);self.assertEqual(r['counts']['duplicate_candidates'],1)
        with self.assertRaises(FileExistsError):score(gold,pred,self.p/'score',rdBase.rdkitVersion,(1,),5)
    def test_unknown_or_duplicate_query_rejected(self):
        g=self.p/'g';r=self.p/'r';g.write_text('{"query_id":"q","P":["CC"]}\n')
        r.write_text('{"query_id":"extra","candidates":[]}\n')
        with self.assertRaises(ValueError):score(g,r,self.p/'o',rdBase.rdkitVersion,(1,),1)
        r.write_text('{"query_id":"q","candidates":[]}\n'*2)
        with self.assertRaises(ValueError):score(g,r,self.p/'o2',rdBase.rdkitVersion,(1,),1)
    def test_runtime_pin_and_K_budget(self):
        with self.assertRaises(ValueError):chemistry('not-installed')
        with self.assertRaises(ValueError):score('unused','unused',self.p/'o',rdBase.rdkitVersion,(2,),1)
    def test_absent_inference_keeps_full_denominator(self):
        g=self.p/'g';r=self.p/'r';g.write_text('{"query_id":"q","P":["CC","CO"]}\n');r.write_text('')
        result=score(g,r,self.p/'o',rdBase.rdkitVersion,(1,),1,missing_inference_reason='unencodable inputs')
        self.assertEqual(result['counts']['queries'],1);self.assertEqual(result['counts']['gold_labels'],2)
        self.assertEqual(result['metrics']['1']['MacroRecall'],0);self.assertEqual(result['inference_status'],'absent')


if __name__=='__main__':unittest.main()
