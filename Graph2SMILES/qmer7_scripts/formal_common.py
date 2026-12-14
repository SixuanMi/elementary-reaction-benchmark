import hashlib,json,os,time
from pathlib import Path
def write_json(path,value):
    path=Path(path);tmp=Path(str(path)+'.tmp');tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');os.replace(tmp,path)
def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def selection_key(record):
    return (record['MacroRecall@30'],record['MicroRecall@30'],-record['step'])
def select_best(records):
    if not records:raise ValueError('No validated checkpoints')
    return max(records,key=selection_key)

