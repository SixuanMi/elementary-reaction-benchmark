"""One candidate list per query; labels are sets, never repeated label rows."""
def evaluate_queries(queries,ks):
    assert queries and all(q['labels'] for q in queries)
    n=len(queries);den=sum(len(set(q['labels'])) for q in queries)
    output=[]
    for k in ks:
        assert isinstance(k,int) and k>0
        hs=[];ds=[];sizes=[]
        for q in queries:
            labels=set(q['labels']); candidates=list(dict.fromkeys(q['candidates']))[:k]
            hs.append(len(set(candidates)&labels));ds.append(len(labels));sizes.append(len(candidates))
        output.append({'K':k,'N':n,'unique_directed_labels':den,'hits':sum(hs),'Recall':sum(h/d for h,d in zip(hs,ds))/n,'Hit':sum(h>0 for h in hs)/n,'Acc':sum(hs)/den,'AllKnown':sum(h==d for h,d in zip(hs,ds))/n,'Recall_upper':sum(min(k,d)/d for d in ds)/n,'Hit_upper':1.0,'Acc_upper':sum(min(k,d) for d in ds)/den,'AllKnown_upper':sum(d<=k for d in ds)/n,'mean_available_topK':sum(sizes)/n,'queries_with_hit':sum(h>0 for h in hs),'queries_all_known':sum(h==d for h,d in zip(hs,ds))})
    return output

def self_test():
    q=[{'labels':['a','b'],'candidates':['a','a','x','b']},{'labels':['c'],'candidates':[]}]
    a,b=evaluate_queries(q,[1,3])
    assert a['Recall']==.25 and a['Hit']==.5 and a['Acc']==1/3 and a['AllKnown']==0
    assert a['Recall_upper']==.75 and a['Acc_upper']==2/3 and a['AllKnown_upper']==.5
    assert b['Recall']==.5 and b['Acc']==2/3 and b['AllKnown']==.5
    assert b['Recall_upper']==b['Acc_upper']==1
    r=evaluate_queries([{'labels':['a','a'],'candidates':['a','a']}],[1])[0]
    assert r['unique_directed_labels']==1 and r['Recall']==r['Acc']==r['Hit']==r['AllKnown']==1
    print('METRIC_SELF_TEST_PASSED')
if __name__=='__main__':self_test()
