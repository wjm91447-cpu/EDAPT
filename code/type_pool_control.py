"""Native type-conditioned means, uniformly applied to both graph benchmarks."""
from unified import ROOT,Store,RECALModel,knn,guard,sha,forbid_labels,dump
from readout_controls import seal_output
import argparse,json,sys,time
import numpy as np
import torch


def type_means(value,types,n_types):
    """Concatenate each native type's mean; an absent type contributes zeros."""
    blocks=[]
    for kind in range(n_types):
        mask=types==kind
        blocks.append(value[mask].mean(0) if mask.any() else value.new_zeros(value.shape[1]))
    return torch.cat(blocks).unsqueeze(0)


@torch.no_grad()
def run(seed):
    torch.set_num_threads(6)
    for ds in ('cadets','theia','trace','streamspot','wget'):
        source=ROOT/'results/EDAPT'/ds/f'seed{seed}';out=ROOT/'results/EDAPT-type-pool'/ds/source.name
        if (out/'SCORE_SEAL.json').exists():continue
        guard();meta=json.loads((ROOT/'data'/ds/'MANIFEST.json').read_text(encoding='utf-8'))
        if meta['split']['granularity']=='entity':
            z=np.load(source/'TARGET_SCORES.npz');ref=np.load(source/'REFERENCE_COMPONENTS.npz')
            seal_output(source,out,z['knn'],ref['knn'],'EDAPT-type-pool',dict(entity_readout_unchanged=True));continue
        started=time.monotonic();checkpoint_hash=sha(source/'checkpoint.pt')
        state=torch.load(source/'checkpoint.pt',map_location='cuda',weights_only=False)
        model=RECALModel(meta['feature_dim'],meta['relations'],state['config']).cuda()
        model.load_state_dict(state['model']);model.eval();store=Store(ROOT/'data'/ds,meta);vectors={}
        for group in ('fit','reference','test'):
            values=[]
            for tag in meta['split'][group]:
                guard();g=store.graph(tag).to(torch.device('cuda'))
                values.append(type_means(model.embed(g),g.ntype,meta['node_types']).float().cpu().numpy());del g
            vectors[group]=np.concatenate(values)
        if sha(source/'checkpoint.pt')!=checkpoint_hash:raise ValueError('Source checkpoint changed')
        scores=knn(vectors['fit'],vectors['test'],10);ref=knn(vectors['fit'],vectors['reference'],10)
        seal_output(source,out,scores,ref,'EDAPT-type-pool',dict(
            pooling='concatenated native-type means; absent type zero; same rule on both graph tasks',
            source_checkpoint_unchanged=True,elapsed_seconds=time.monotonic()-started,
            implementation_reference='MAGIC utils/poolers.py native type-specific mean, applied uniformly to graph tasks'))
        del model;torch.cuda.empty_cache();print('TYPE_POOL_FROZEN',ds,seed,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);a=p.parse_args()
    sys.addaudithook(forbid_labels);run(a.seed)
