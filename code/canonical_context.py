"""Exact symbolic equality classes for a fixed-depth typed incoming GAT."""
import numpy as np


class ContextClasses:
    def __init__(self,depth):self.depth=depth;self.initial={};self.layers=[{} for _ in range(depth)]
    def classes(self,x,edges,relations):
        unique,inverse=np.unique(x,axis=0,return_inverse=True);mapped=[]
        for row in unique:
            key=np.ascontiguousarray(row).tobytes()
            if key not in self.initial:self.initial[key]=len(self.initial)
            mapped.append(self.initial[key])
        colors=np.asarray(mapped,dtype=np.int64)[inverse];n=len(colors);source,destination=edges
        for table in self.layers:
            rows=np.c_[destination,relations,colors[source]].astype(np.int64)
            rows=rows[np.lexsort((rows[:,2],rows[:,1],rows[:,0]))]
            at=np.flatnonzero(np.r_[True,np.any(rows[1:]!=rows[:-1],axis=1)])
            unique_rows=rows[at];multiplicity=np.diff(np.r_[at,len(rows)]);entry=np.c_[unique_rows[:,1:],multiplicity]
            boundary=np.r_[0,np.flatnonzero(unique_rows[1:,0]!=unique_rows[:-1,0])+1,len(unique_rows)]
            empty={}
            for old in np.unique(colors):
                key=(int(old),b'')
                if key not in table:table[key]=len(table)
                empty[int(old)]=table[key]
            result=np.asarray([empty[int(old)] for old in colors],dtype=np.int64)
            for begin,end in zip(boundary[:-1],boundary[1:]):
                node=int(unique_rows[begin,0]);key=(int(colors[node]),entry[begin:end].tobytes())
                if key not in table:table[key]=len(table)
                result[node]=table[key]
            colors=result
        return colors


class CanonicalVectors:
    def __init__(self):self.prototypes={}
    def apply(self,colors,vectors):
        kinds,first,inverse=np.unique(colors,return_index=True,return_inverse=True);representatives=[]
        for kind,position in zip(kinds,first):
            key=int(kind)
            if key not in self.prototypes:self.prototypes[key]=vectors[position].copy()
            representatives.append(self.prototypes[key])
        return np.asarray(representatives)[inverse]
