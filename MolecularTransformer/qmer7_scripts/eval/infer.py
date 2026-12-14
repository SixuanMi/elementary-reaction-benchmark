# Python 3.5, native OpenNMT 0.4.1 beam search; observation hooks only.
import sys,os,json,gzip,math,hashlib,argparse,time,traceback
from pathlib import Path
R=Path(sys.argv[1]);ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import torch,onmt.opts
from onmt.translate.translator import build_translator
from onmt.translate.translation import TranslationBuilder
from onmt.inputters import EOS_WORD
m=json.loads((R/'manifest.json').read_text())
seed=int(m.get('seed',2025))
torch.set_num_threads(4);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
assert torch.__version__=='0.4.1' and torch.cuda.is_available()
assert hashlib.sha256(Path(m['checkpoint']).read_bytes()).hexdigest()==m['checkpoint_sha256']
p=argparse.ArgumentParser();onmt.opts.translate_opts(p)
opt=p.parse_args(['-model',m['checkpoint'],'-src',str(R/(m['chunks'][0]['stem']+'.src.txt')),'-output',os.devnull,'-gpu','0','-beam_size','128','-n_best','128','-batch_size','8','-max_length','200','-replace_unk','-fast'])
(R/'effective_decode_options.json').write_text(json.dumps(vars(opt),indent=2))
translator=build_translator(opt,report_score=False)
assert not translator.model.training
assert next(translator.model.parameters()).dtype==torch.float32
source_vocab=translator.fields['src'].vocab;target_vocab=translator.fields['tgt'].vocab
(R/'checkpoint_vocabulary.json').write_text(json.dumps({'src':source_vocab.itos,'tgt':target_vocab.itos},indent=2))
original=TranslationBuilder.from_batch;rows={};chunk={};started=time.time();done=0

def atomic(name,obj):
 t=R/(name+'.tmp');t.write_text(json.dumps(obj,indent=2));t.replace(R/name)

def observe(self,b):
 result=original(self,b);positions={int(q):i for i,q in enumerate(b['batch'].indices.tolist())}
 eos=self.fields['tgt'].vocab.stoi[EOS_WORD]
 for q,tr in zip(sorted(positions),result):
  assert q not in rows
  pos=positions[q];cand=[]
  for j,tokens in enumerate(tr.pred_sents):
   ids=[int(x) for x in b['predictions'][pos][j]];score=float(b['scores'][pos][j]);raw=[]
   for idx in ids:
    if idx==eos:break
    raw.append(target_vocab.itos[idx])
   cand.append({'rank':j+1,'smiles':''.join(tokens),'raw_smiles':''.join(raw),'score':score if math.isfinite(score) else str(score),'raw_token_ids':ids,'ended_with_eos':bool(ids and ids[-1]==eos),'unk_output_tokens':raw.count('<unk>')})
  assert len(cand)==128
  rows[q]={'query_index':chunk['start']+q,'source_tokens':tr.src_raw,'candidates':cand}
 atomic('inference_progress.json',{'status':'running','split':chunk['split'],'chunk':chunk['stem'],'completed_R':done,'current_chunk_R':len(rows),'total_R':sum(x['unique_R'] for x in m['splits'].values()),'elapsed_seconds':time.time()-started,'updated_at':time.time()})
 return result
TranslationBuilder.from_batch=observe
try:
 for chunk in m['chunks']:
  out=R/(chunk['stem']+'.raw.jsonl.gz');assert not out.exists(),'Refuse overwrite; explicit resume required'
  src=R/(chunk['stem']+'.src.txt');assert hashlib.sha256(src.read_bytes()).hexdigest()==chunk['src_sha256']
  batch=8
  while True:
   rows.clear()
   try:
    translator.translate(src_path=str(src),tgt_path=None,src_dir='',batch_size=batch,attn_debug=False)
    break
   except RuntimeError as e:
    if 'out of memory' not in str(e).lower() or batch==1:raise
    with (R/'oom_batch_retries.jsonl').open('a') as f:f.write(json.dumps({'chunk':chunk['stem'],'old_batch':batch,'new_batch':batch//2,'error':str(e)})+'\n')
    batch//=2;torch.cuda.empty_cache()
  assert sorted(rows)==list(range(chunk['end']-chunk['start']))
  tmp=Path(str(out)+'.tmp')
  with gzip.open(str(tmp),'wt') as f:
   for k in sorted(rows):f.write(json.dumps(rows[k])+'\n')
  tmp.replace(out);done+=len(rows)
  with (R/'inference_chunks.jsonl').open('a') as f:f.write(json.dumps(dict(chunk,queries=len(rows),batch_size=batch,seconds=time.time()-started))+'\n')
 atomic('inference_done.json',{'status':'completed','unique_R':done,'seconds':time.time()-started})
 atomic('inference_progress.json',{'status':'completed','completed_R':done,'updated_at':time.time()})
except BaseException:
 atomic('inference_failed.json',{'traceback':traceback.format_exc()});raise
