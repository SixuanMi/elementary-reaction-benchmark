"""Project complete benchmark exports into physically separate input and scoring streams."""
import csv,gzip,json,hashlib,itertools,os,multiprocessing as mp
from pathlib import Path
from qmer import WORK,ID,OOD,source,public,oracle
from score import locations

EXPECTED={'val':(74041,351080),'test':(73720,351114),'ood_size':(20000,64427),'ood_element':(20000,62436)}

def validate_input(item):
    rid,s,frozen=item
    try:
        graph=public.build_query_input(s);sig=public.input_hash(graph)
        if frozen and frozen!=sig: raise ValueError('Frozen R digest mismatch')
        r=source(s);r.update(product_bonds=r['reactant_bonds'],product_charges=r['reactant_charges'],product_aromas=r['reactant_aromas'])
        if oracle(r)!=graph['smiles']:raise ValueError('R decode mismatch')
        return None
    except Exception as e:return dict(R_id=rid,error=str(e))

def main():
    out=WORK/'eval_v1';out.mkdir(exist_ok=True)
    reports={}
    for split,(nq,nlabels) in EXPECTED.items():
        root,queries=locations(split)
        with gzip.open(root/'endpoints.csv.gz','rt') as f:
            endpoints={int(r['node_number']):r['canonical_unmapped_smiles'] for r in csv.DictReader(f)}
        seen=set();labels=0;errors=[]
        inp=out/(split+'.inputs.jsonl.gz');gold=out/(split+'.gold.jsonl.gz')
        with gzip.open(queries,'rt') as f,gzip.open(str(inp)+'.tmp','wt') as iout,gzip.open(str(gold)+'.tmp','wt') as gout,mp.get_context('fork').Pool(4) as pool:
            while True:
                buf=[]
                for line in itertools.islice(f,2048):
                    q=json.loads(line);rid=q['R_endpoint_id']
                    assert rid not in seen;seen.add(rid)
                    products=[endpoints[n] for n in q['P_node_numbers']]
                    assert len(set(products))==q['n_labels']==len(products)==q['full_n_products']
                    labels+=len(products)
                    iout.write(json.dumps(dict(R_id=rid,R=q['R_unmapped_smiles']))+'\n')
                    gout.write(json.dumps(dict(R_id=rid,products=products))+'\n')
                    buf.append((rid,q['R_unmapped_smiles'],q.get('public_input_sha256')))
                if not buf:break
                errors.extend(err for err in pool.map(validate_input,buf,64) if err is not None)
        assert (len(seen),labels)==(nq,nlabels)
        os.replace(str(inp)+'.tmp',inp);os.replace(str(gold)+'.tmp',gold)
        reports[split]=dict(queries=nq,labels=labels,R_encoding_failures=len(errors),files={})
        for path in (inp,gold):
            with open(path,'rb') as f:reports[split]['files'][path.name]=hashlib.file_digest(f,'sha256').hexdigest()
        (out/(split+'.exceptions.json')).write_text(json.dumps(errors,indent=2))
        (out/'counts.json').write_text(json.dumps(reports,indent=2));print(split,reports[split],flush=True)
if __name__=='__main__':main()
