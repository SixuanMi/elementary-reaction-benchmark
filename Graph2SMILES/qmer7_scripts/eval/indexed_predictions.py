import json
class IndexedPredictions:
    """Keep only query IDs and file offsets in RAM, not B=128 candidate objects."""
    def __init__(self,path):
        self.path=path;self.offsets={}
        with open(path,'rb') as f:
            while True:
                offset=f.tell();line=f.readline()
                if not line:break
                row=json.loads(line);q=row['query_id']
                if q in self.offsets:raise ValueError('Duplicate predicted query: '+q)
                self.offsets[q]=(offset,len(line))
    def __bool__(self):return bool(self.offsets)
    def pop(self,q,default=None):
        pos=self.offsets.pop(q,None)
        if pos is None:return default
        with open(self.path,'rb') as f:f.seek(pos[0]);return json.loads(f.read(pos[1]))
