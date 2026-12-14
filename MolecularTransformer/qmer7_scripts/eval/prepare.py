import csv,gzip,json,os,re,hashlib,sys
from pathlib import Path
R=Path(sys.argv[1]); ROOT=Path(__file__).resolve().parents[2]
DATA=Path(os.environ.get('QMER_DATA_DIR', str(ROOT/'data')))
ID=Path(os.environ.get('QMER_ID_DIR', str(DATA/'id')))
OOD=Path(os.environ.get('QMER_OOD_DIR', str(DATA/'ood')))
pat=re.compile(r'(\[[^\]]+]|Br?|Cl?|N|O|S|P|F|I|b|c|n|o|s|p|\(|\)|\.|=|#|-|\+|\\|\/|:|~|@|\?|>|\*|\$|\%[0-9]{2}|[0-9])')
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
best=ROOT/'runs/full_seed2025_20261113_01/best.pt'
selected=json.loads(best.with_name('best.json').read_text());assert sha(best)==selected['sha256'];assert selected['validation']['seed']==2025
vocab=set(json.loads((ROOT/'processed/qmer7_noss_mt041_20261106/text_ready.json').read_text())['train_vocabulary'])
m={'checkpoint':str(best),'checkpoint_sha256':sha(best),'beam_size':128,'n_best':128,'batch_size':8,'max_length':200,'replace_unk':True,'fast':True,'precision':'FP32','Ks':[1,3,5,10,20,30,50],'splits':{},'chunks':[],'adapter':str(OOD/'r_only_adapter.py'),'adapter_sha256':sha(OOD/'r_only_adapter.py')}
for name,path,N,L in [('test',ID/'test.csv.gz',73720,351114),('ood_size',OOD/'ood_size.csv.gz',20000,64427),('ood_element',OOD/'ood_element.csv.gz',20000,62436)]:
 assert sha(path)==json.loads((path.parent/'FILES_SHA256.json').read_text())['files'][path.name]['sha256']
 groups={}; rows=0; max_tgt=0; target_oov_rows=0
 with gzip.open(path,'rt') as f:
  for row in csv.DictReader(f):
   r,p=row['R_unmapped_smiles'],row['P_unmapped_smiles'];groups.setdefault(r,set()).add(p); rows+=1
   pt=pat.findall(p);assert ''.join(pt)==p;max_tgt=max(max_tgt,len(pt));target_oov_rows+=bool(set(pt)-vocab)
 assert len(groups)==N and sum(map(len,groups.values()))==L==rows
 d=R/name;d.mkdir(exist_ok=True);queries=[]
 for idx,r in enumerate(sorted(groups)):
  tokens=pat.findall(r); assert ''.join(tokens)==r
  queries.append({'query_index':idx,'R':r,'P':sorted(groups[r]),'oov_tokens':sorted(set(tokens)-vocab)})
 with gzip.open(str(d/'queries.jsonl.gz'),'wt') as f:
  for q in queries:f.write(json.dumps(q)+'\n')
 # First eight queries provide immediate evidence for each split; remaining chunks are 512 R.
 bounds=[(0,8)]+[(a,min(a+512,N)) for a in range(8,N,512)]
 for num,(a,b) in enumerate(bounds):
  stem=name+'/%05d'%num
  src=R/(stem+'.src.txt');src.write_text(''.join(' '.join(pat.findall(q['R']))+'\n' for q in queries[a:b]))
  m['chunks'].append({'split':name,'stem':stem,'start':a,'end':b,'src_sha256':sha(src)})
 m['splits'][name]={'unique_R':N,'labels':L,'csv_sha256':sha(path),'source':str(path),'oov_R':sum(bool(q['oov_tokens']) for q in queries),'oov_token_types':sorted(set(t for q in queries for t in q['oov_tokens'])),'target_oov_rows':target_oov_rows,'max_src_tokens':max(len(pat.findall(q['R'])) for q in queries),'max_tgt_tokens':max_tgt}
# Probe every set before advancing through remaining ID/OOD queries.
m['chunks'].sort(key=lambda c:(c['start']!=0,['test','ood_size','ood_element'].index(c['split']),c['start']))
m['code_sha256']={p.name:sha(p) for p in (R/'code').iterdir() if p.is_file()}
m['dataset_release']='Reaction-QM_OOD_20kR_intact_formula_20261109'
m['seed']=2025;m['selected_step']=selected['step'];m['selection_criterion']='minimum full-val cross_entropy'
(R/'manifest.json').write_text(json.dumps(m,indent=2));print(json.dumps(m['splits'],indent=2))
