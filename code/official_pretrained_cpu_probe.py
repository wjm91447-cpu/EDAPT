"""CPU diagnostic of verified official embeddings under the current normal index."""
from unified import ROOT,guard,dump,sha,forbid_labels
from supplied_magic_encoder import load
from paper_input_store import PaperInputStore
from pathlib import Path
import json,sys,time
import numpy as np
import torch
from scipy.spatial import cKDTree


def unique_rows(a):
    a=np.ascontiguousarray(a)
    _,first,inverse,counts=np.unique(a.view(np.dtype((np.void,a.dtype.itemsize*a.shape[1]))).ravel(),return_index=True,return_inverse=True,return_counts=True)
    return a[first],inverse,counts


def score(index,weights,queries,ks):
    unique,inverse,_=unique_rows(queries)
    tree=cKDTree(index);distance,which=tree.query(unique,k=min(max(ks),len(index)),workers=3)
    if distance.ndim==1:distance=distance[:,None];which=which[:,None]
    multiplicity=weights[which];before=np.cumsum(multiplicity,axis=1)-multiplicity
    result={}
    for k in ks:
        use=np.minimum(multiplicity,np.maximum(k-before,0))
        if not np.all(use.sum(1)==k):raise ValueError('Duplicate weights lost')
        result[k]=((distance*use).sum(1)/k)[inverse]
    return result


def run():
    ds='cadets';torch.set_num_threads(3);guard();started=time.monotonic()
    model,receipt=load(ds);meta=json.loads((ROOT/'data'/ds/'MANIFEST.json').read_text(encoding='utf-8'))
    class StreamingStore(PaperInputStore):
        def arrays(self,tag):
            z=super().arrays(tag)
            while len(self.cache)>1:self.cache.popitem(last=False)
            return z
    store=StreamingStore(ROOT/'data'/ds,meta);cache=ROOT/'cache/official_pretrained'/ds/receipt['sha256'][:16];cache.mkdir(parents=True,exist_ok=True);vectors={}
    for group in ('fit','reference','test'):
        blocks=[]
        for tag in meta['split'][group]:
            path=cache/(tag+'.npy')
            if path.exists():value=np.load(path)
            else:
                guard();graph=store.graph(tag)
                with torch.no_grad():value=model.embed(graph).numpy()
                np.save(path,value,allow_pickle=False);del graph
            blocks.append(value);print('OFFICIAL_CPU_EMBED',tag,len(value),'seconds',time.monotonic()-started,flush=True)
        vectors[group]=np.concatenate(blocks)
    index=vectors['fit'];center=index.mean(0,dtype=np.float64);scale=index.std(0,dtype=np.float64);scale[scale<1e-6]=1.
    unique,_,counts=unique_rows(index);normalized=(unique-center)/scale
    ref=score(normalized,counts,(vectors['reference']-center)/scale,[10,200])
    target=score(normalized,counts,(vectors['test']-center)/scale,[10,200])
    ids=np.load(ROOT/'results/EDAPT/cadets/seed0/TARGET_SCORES.npz')['ids'];plan=ROOT/'R3_OFFICIAL_PRETRAINED_DIAGNOSTIC_PLAN.json'
    for k in (10,200):
        variant=f'MAGIC-official-pretrained-fit2-k{k}';out=ROOT/'results'/variant/ds/'seed0'
        if (out/'SCORE_SEAL.json').exists():continue
        out.mkdir(parents=True,exist_ok=True);tau=float(np.quantile(ref[k],.99))
        np.savez_compressed(out/'TARGET_SCORES.npz',ids=ids,score=target[k])
        np.savez_compressed(out/'REFERENCE_COMPONENTS.npz',score=ref[k],threshold=np.array(tau))
        dump(out/'PRETRAINED_AUDIT.json',dict(receipt=receipt,index_points=len(index),unique_vectors=len(unique),k=k,operator_parity='audit/R3_OFFICIAL_ENCODER_PARITY.json',
            wider_original_benign_pretraining=True,not_independent_confirmation=True,labels_read=False,elapsed_seconds=time.monotonic()-started))
        dump(out/'SCORE_SEAL.json',dict(dataset=ds,variant=variant,seed=0,granularity='entity',evaluated_units=len(ids),threshold=tau,reference_quantile=.99,
            config_file=str(plan),config_sha256=sha(plan),code_sha256=sha(__file__),manifest_sha256=sha(ROOT/'data'/ds/'MANIFEST.json'),
            score_files={n:sha(out/n) for n in ('TARGET_SCORES.npz','REFERENCE_COMPONENTS.npz','PRETRAINED_AUDIT.json')},
            model_and_threshold_frozen_before_labels=True,labels_read=False,development_only=True,replication_unit='one verified supplied pretrained checkpoint'))
        print('OFFICIAL_PRETRAINED_SCORES_FROZEN',variant,flush=True)


if __name__=='__main__':sys.addaudithook(forbid_labels);run()
