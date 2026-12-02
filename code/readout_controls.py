"""Two uniform, finite readout controls on the same frozen EDAPT encoders.

No retraining, target labels, or dataset-specific weights. This comparison was
specified after observing the first panel; it is development, not independent
attack confirmation. All original fusion outputs remain intact.
"""
from unified import ROOT,Store,RECALModel,embed,dump,sha,forbid_labels,guard
from pathlib import Path
import argparse,json,sys,time
import numpy as np
import torch


class LocalDensity:
    def __init__(self,reference,k=10,device='cuda'):
        self.center=reference.mean(0);self.scale=reference.std(0);self.scale[self.scale<1e-6]=1
        self.device=device;self.k=min(k,len(reference)-1)
        self.reference=torch.as_tensor((reference-self.center)/self.scale,dtype=torch.float32,device=device)
        all_dist=[];all_idx=[]
        with torch.no_grad():
            for start in range(0,len(reference),512):
                distance=torch.cdist(self.reference[start:start+512],self.reference)
                n=len(distance);distance[torch.arange(n,device=device),torch.arange(start,start+n,device=device)]=torch.inf
                value,index=distance.topk(self.k,largest=False);all_dist.append(value);all_idx.append(index)
            dist=torch.cat(all_dist);index=torch.cat(all_idx)
            self.kdistance=dist[:,-1]
            self.lrd=1/torch.maximum(dist,self.kdistance[index]).mean(1).clamp_min(1e-12)

    @torch.no_grad()
    def score(self,values):
        out=[]
        for start in range(0,len(values),512):
            x=torch.as_tensor((values[start:start+512]-self.center)/self.scale,dtype=torch.float32,device=self.device)
            value,index=torch.cdist(x,self.reference).topk(self.k,largest=False)
            reach=torch.maximum(value,self.kdistance[index]).mean(1).clamp_min(1e-12)
            out.append((self.lrd[index]*reach[:,None]).mean(1).cpu().numpy())
        return np.concatenate(out)


def seal_output(source,destination,score,ref,method,extra=None):
    destination.mkdir(parents=True,exist_ok=True)
    data=np.load(source/'TARGET_SCORES.npz')
    source_seal=json.loads((source/'SCORE_SEAL.json').read_text(encoding='utf-8'))
    if not np.isfinite(score).all() or not np.isfinite(ref).all():raise ValueError('Nonfinite readout')
    if len(score)!=len(data['ids']):raise ValueError('Evaluation population changed')
    threshold=float(np.quantile(ref,.99))
    np.savez_compressed(destination/'TARGET_SCORES.npz',ids=data['ids'],score=score)
    np.savez_compressed(destination/'REFERENCE_COMPONENTS.npz',score=ref,threshold=np.array(threshold))
    receipt=dict(source_checkpoint=str(source/'checkpoint.pt'),source_checkpoint_sha256=sha(source/'checkpoint.pt'),
                 source_score_seal_sha256=sha(source/'SCORE_SEAL.json'),method=method,no_retraining=True,
                 scoring_labels_read=False,threshold_source='held-out normal reference q99',
                 selection_status='fixed readout control after first observed historical benchmark panel; exploratory development',
                 **(extra or {}))
    dump(destination/'READOUT_DEFINITION.json',receipt)
    dump(destination/'SCORE_SEAL.json',dict(source_seal,variant=method,threshold=threshold,labels_read=False,
         score_files={name:sha(destination/name) for name in ('TARGET_SCORES.npz','REFERENCE_COMPONENTS.npz','READOUT_DEFINITION.json')},
         original_source_seal=str(source/'SCORE_SEAL.json'),readout_code_sha256=sha(__file__)))


def update(include_local=True):
    torch.set_num_threads(6)
    for source in sorted((ROOT/'results/EDAPT').glob('*/seed*')):
        if not (source/'SCORE_SEAL.json').exists():continue
        ds=source.parent.name;seed=int(source.name[4:]);guard()
        dest=ROOT/'results/EDAPT-distance'/ds/source.name
        if not (dest/'SCORE_SEAL.json').exists():
            data=np.load(source/'TARGET_SCORES.npz');ref=np.load(source/'REFERENCE_COMPONENTS.npz')
            seal_output(source,dest,data['knn'],ref['knn'],'EDAPT-distance')
        if not include_local:continue
        destination=ROOT/'results/EDAPT-local-density'/ds/source.name
        if (destination/'SCORE_SEAL.json').exists():continue
        print('LOCAL_DENSITY_CONTROL',ds,seed,flush=True);start=time.monotonic()
        meta=json.loads((ROOT/'data'/ds/'MANIFEST.json').read_text(encoding='utf-8'));store=Store(ROOT/'data'/ds,meta)
        state=torch.load(source/'checkpoint.pt',weights_only=False,map_location='cuda')
        model=RECALModel(meta['feature_dim'],meta['relations'],state['config']).cuda();model.load_state_dict(state['model']);model.eval()
        reference=np.load(source/'FIT_NEIGHBOR_INDEX.npy');density=LocalDensity(reference,k=10)
        arrays={}
        for group in ('reference','test'):
            values=[]
            for tag in meta['split'][group]:
                guard();g=store.graph(tag).to(torch.device('cuda'))
                z=embed(model,g,meta['split']['granularity']);del g
                values.append(density.score(z))
            arrays[group]=np.concatenate(values)
        seal_output(source,destination,arrays['test'],arrays['reference'],'EDAPT-local-density',
                    dict(local_density_rule='Breunig LOF novelty readout, k10; training index self excluded; reachability max(distance,kdistance(neighbor))',
                         density_floor=1e-12,neighbor_index_sha256=sha(source/'FIT_NEIGHBOR_INDEX.npy'),elapsed_seconds=time.monotonic()-start))
        del model,density;torch.cuda.empty_cache()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--distance-only',action='store_true');a=p.parse_args()
    sys.addaudithook(forbid_labels);update(not a.distance_only)
