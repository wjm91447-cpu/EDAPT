"""Convert the five existing official MAGIC graph releases without reparsing raw logs.

Run in dgl_cu124 for the upstream DGL pickle format. The training program uses
the user's pytorch_new environment and the existing PyG EDAPT core.
"""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='4'
import hashlib,json,pickle,sys,time
from pathlib import Path
import torch
import numpy as np
import psutil

ROOT=Path(__file__).resolve().parents[1]
SOURCE=Path(os.environ.get('MAGIC_SOURCE', ROOT/'upstream_magic'))
sys.path.insert(0,str(SOURCE))
from utils.loaddata import StreamspotDataset,WgetDataset  # Required upstream pickle class names.


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for b in iter(lambda:stream.read(1<<20),b''):h.update(b)
    return h.hexdigest()


def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8');os.replace(tmp,path)


def convert(home,tag,g,node_types,relations):
    out=home/(tag+'.npz')
    if out.exists():
        z=np.load(out);return dict(tag=tag,nodes=int(z['num_nodes']),edges=len(z['etype']),file=str(out),sha256=sha(out))
    n=g.num_nodes();u,v=g.edges(order='eid')
    etype=g.edata['type'].cpu().numpy().reshape(-1).astype(np.int32)
    ntype=g.ndata['type'].cpu().numpy().reshape(-1).astype(np.int32)
    edges=np.stack([u.cpu().numpy(),v.cpu().numpy()]).astype(np.int64)
    if len(ntype)!=n or np.min(ntype)<0 or np.max(ntype)>=node_types or np.min(etype)<0 or np.max(etype)>=relations:
        raise ValueError('Upstream type vocabulary mismatch')
    # Same feature formula in all five benchmarks. Graph-local observed counts,
    # no label, UUID, scenario name, path keyword, attack-stage or timestamp answer.
    x=np.zeros((n,node_types+2*relations),dtype=np.float32);x[np.arange(n),ntype]=1
    for r in range(relations):
        sel=etype==r
        x[:,node_types+2*r]=np.minimum(np.log2(1+np.bincount(edges[0,sel],minlength=n)),16)/16
        x[:,node_types+2*r+1]=np.minimum(np.log2(1+np.bincount(edges[1,sel],minlength=n)),16)/16
    np.savez_compressed(out,num_nodes=np.array(n),edge_index=edges,etype=etype,ntype=ntype,x=x)
    return dict(tag=tag,nodes=n,edges=len(etype),file=str(out),sha256=sha(out))


def main():
    rows=[]
    for name in ('cadets','theia','trace','streamspot','wget'):
        if (ROOT/'STOP').exists():raise InterruptedError('User STOP')
        if psutil.virtual_memory().available<12*1024**3:raise MemoryError('Keep12GiB available during conversion')
        home=ROOT/'data'/name;home.mkdir(parents=True,exist_ok=True)
        if (home/'MANIFEST.json').exists():
            rows.append(json.loads((home/'MANIFEST.json').read_text(encoding='utf-8')));continue
        inputs=[];graphs=[]
        if name in ('cadets','theia','trace'):
            mp=SOURCE/'data'/name/'metadata.json';meta=json.loads(mp.read_text(encoding='utf-8'))
            inputs.append(dict(path=str(mp),sha256=sha(mp)))
            nf,nr=meta['node_feature_dim'],meta['edge_feature_dim']
            # Earlier three benign graphs; last historical fourth graph is not
            # assumed temporally available. Hold train2 for normal calibration.
            tags=['train0','train1','train2']+[f'test{i}' for i in range(meta['n_test'])]
            labels=[];offset=0
            malicious=meta['malicious'][0]
            if isinstance(malicious[0],(list,tuple)):
                raise ValueError('Unexpected nested malicious node IDs; inspect explicitly')
            positives=np.asarray(malicious,dtype=np.int64)
            for tag in tags:
                path=SOURCE/'data'/name/(tag+'.pkl');inputs.append(dict(path=str(path),sha256=sha(path)))
                with path.open('rb') as stream:g=pickle.load(stream)
                graphs.append(convert(home,tag,g,nf,nr))
                if tag.startswith('test'):
                    y=np.isin(np.arange(g.num_nodes(),dtype=np.int64)+offset,positives).astype(np.uint8)
                    labels.append(y);offset+=g.num_nodes()
                del g
            if offset<=int(positives.max()):raise ValueError('Malicious index exceeds complete test population')
            np.savez_compressed(home/'labels.npz',labels=np.concatenate(labels),ids=np.arange(offset),
                                source='official MAGIC metadata; ThreaTrace dense benchmark annotations')
            split=dict(fit=['train0','train1'],reference=['train2'],test=[t for t in tags if t.startswith('test')],
                       granularity='entity',training_graph3_excluded=True,
                       original_annotation_curated_benchmark=True,precise_UUID_attribution=False,
                       chronological_availability_not_proven_by_pickle_alone=True)
        else:
            path=SOURCE/'data'/name/'graphs.pkl';inputs.append(dict(path=str(path),sha256=sha(path)))
            with path.open('rb') as stream:dataset=pickle.load(stream)
            nf=max(int(g.ndata['type'].max()) for g,_ in dataset)+1
            nr=max(int(g.edata['type'].max()) for g,_ in dataset)+1
            y=np.asarray([label for _,label in dataset],dtype=np.uint8)
            benign=np.flatnonzero(y==0);rng=np.random.RandomState(42);rng.shuffle(benign)
            ntest=int(round(.2*len(benign)));nref=int(round(.16*len(benign)))
            fit=benign[ntest+nref:];reference=benign[ntest:ntest+nref]
            test=np.r_[benign[:ntest],np.flatnonzero(y==1)];test.sort()
            tags=[f'graph{i:03d}' for i in range(len(dataset))]
            for i,(g,_) in enumerate(dataset):
                graphs.append(convert(home,tags[i],g,nf,nr))
                if (i+1)%25==0:print(name,'converted',i+1,'/',len(dataset),flush=True)
            np.savez_compressed(home/'labels.npz',labels=y[test],ids=test,
                                source='official graph/batch scenario annotations; no entity gold available')
            split=dict(fit=[tags[i] for i in fit],reference=[tags[i] for i in reference],test=[tags[i] for i in test],
                       granularity='graph',benign_fit_fraction=.64,benign_reference_fraction=.16,benign_test_fraction=.20,
                       fixed_split_seed=42,test_benign=ntest,test_attack=int(y.sum()),
                       graph_order_not_claimed_temporal=True)
            del dataset
        manifest=dict(dataset=name,node_types=nf,relations=nr,feature_dim=nf+2*nr,
                      feature_rule='one-hot native type + log2(1+directed per-relation degree) clipped16/divided16',
                      label_fields_in_features=False,inputs=inputs,graphs=graphs,split=split,
                      source_repository=str(SOURCE),conversion_code_sha256=sha(__file__),complete=True)
        save(home/'MANIFEST.json',manifest);rows.append(manifest)
        print(name,'COMPLETE',len(graphs),'graphs',sum(r['nodes'] for r in graphs),'nodes',flush=True)
    save(ROOT/'DATASET_MANIFEST.json',rows)
    print('FIVE_DATASETS_READY',flush=True)


if __name__=='__main__':main()
