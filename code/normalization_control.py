"""One fixed normal-only BatchNorm recalibration control, all five datasets.

Replays and verifies the original normal index identities. Trainable parameters
remain bitwise equal; only BatchNorm running buffers are recalibrated on fitting
graphs. Source checkpoints and labels remain read-only. This is an exploratory
control motivated by the initial seed instability, not a new attack test.
"""
from unified import ROOT,Store,RECALModel,embed,knn,dump,sha,forbid_labels,guard
import json,sys,time
from pathlib import Path
import numpy as np
import torch


def replay_index(manifest,seed,config):
    rng=np.random.RandomState(seed);split=manifest['split'];fit=split['fit']
    graphs={g['tag']:g for g in manifest['graphs']}
    for step in range(config['optimizer_updates']):
        if step%len(fit)==0:order=rng.permutation(len(fit))
        tag=fit[int(order[step%len(fit)])];n=graphs[tag]['edges']
        if n>config['training_edge_cap']:rng.choice(n,config['training_edge_cap'],replace=False)
    index={}
    for tag in fit:
        n=graphs[tag]['nodes'];cap=config['knn_reference_cap']//len(fit)
        index[tag]=rng.choice(n,cap,replace=False) if split['granularity']=='entity' and n>cap else None
    return index


def run(ds,seed):
    guard();torch.set_num_threads(6)
    source=ROOT/'results/EDAPT'/ds/f'seed{seed}';out=ROOT/'results/EDAPT-normalization-control'/ds/source.name
    if (out/'SCORE_SEAL.json').exists():return
    out.mkdir(parents=True,exist_ok=True);started=time.monotonic()
    meta=json.loads((ROOT/'data'/ds/'MANIFEST.json').read_text(encoding='utf-8'))
    config=json.loads((ROOT/'EXPERIMENT_CONFIG.json').read_text(encoding='utf-8'))
    checkpoint_hash=sha(source/'checkpoint.pt')
    state=torch.load(source/'checkpoint.pt',weights_only=False,map_location='cuda')
    model=RECALModel(meta['feature_dim'],meta['relations'],state['config']).cuda();model.load_state_dict(state['model']);model.eval()
    before={key:value.detach().cpu().clone() for key,value in model.state_dict().items()}
    index=replay_index(meta,seed,config);store=Store(ROOT/'data'/ds,meta);parts=[]
    for tag in meta['split']['fit']:
        g=store.graph(tag).to(torch.device('cuda'));value=embed(model,g,meta['split']['granularity']);del g
        parts.append(value if index[tag] is None else value[index[tag]])
    original_index=np.load(source/'FIT_NEIGHBOR_INDEX.npy');replayed=np.concatenate(parts)
    maximum=float(np.max(np.abs(replayed-original_index)))
    if not np.allclose(replayed,original_index,rtol=1e-5,atol=1e-4):
        raise ValueError('Original index identity/RNG replay failed; do not confound normalization with index changes')
    del parts,replayed,original_index
    batchnorms=[module for module in model.modules() if isinstance(module,torch.nn.modules.batchnorm._BatchNorm)]
    if not batchnorms:raise ValueError('No BatchNorm module in this checkpoint')
    for module in batchnorms:
        module.reset_running_stats();module.momentum=None;module.train()
    with torch.no_grad():
        for tag in meta['split']['fit']:
            guard();g=store.graph(tag).to(torch.device('cuda'));model.embed(g);del g
    model.eval()
    changed=[]
    for key,value in model.state_dict().items():
        if not torch.equal(before[key],value.detach().cpu()):
            if not key.endswith(('running_mean','running_var','num_batches_tracked')):
                raise ValueError('Trainable parameter changed during normal-only control: '+key)
            changed.append(key)
    torch.save(dict(model=model.state_dict(),config=state['config'],source_checkpoint_sha256=checkpoint_hash,
                    only_batchnorm_running_buffers_changed=changed),out/'checkpoint.pt')
    fit=[]
    for tag in meta['split']['fit']:
        g=store.graph(tag).to(torch.device('cuda'));value=embed(model,g,meta['split']['granularity']);del g
        fit.append(value if index[tag] is None else value[index[tag]])
    fit=np.concatenate(fit);score_arrays={}
    for group in ('reference','test'):
        parts=[]
        for tag in meta['split'][group]:
            guard();g=store.graph(tag).to(torch.device('cuda'));value=embed(model,g,meta['split']['granularity']);del g
            parts.append(knn(fit,value,k=10))
        score_arrays[group]=np.concatenate(parts)
    original=np.load(source/'TARGET_SCORES.npz');ids=original['ids'];s=score_arrays['test'];ref=score_arrays['reference']
    if len(s)!=len(ids) or not np.isfinite(s).all() or not np.isfinite(ref).all():raise ValueError('Scored population or finite-value check failed')
    threshold=float(np.quantile(ref,.99))
    np.savez_compressed(out/'TARGET_SCORES.npz',ids=ids,score=s)
    np.savez_compressed(out/'REFERENCE_COMPONENTS.npz',score=ref,threshold=np.array(threshold))
    if sha(source/'checkpoint.pt')!=checkpoint_hash:raise ValueError('Source checkpoint changed')
    dump(out/'NORMALIZATION_AUDIT.json',dict(original_index_replay_max_abs_error=maximum,
         exact_same_normal_index_identities=True,trainable_parameters_bitwise_unchanged=True,
         changed_running_buffers=changed,labels_read=False,
         fitting_graphs=meta['split']['fit'],normal_reference_not_used_to_update_model=True,
         batchnorm_passes=1,graph_weighting='cumulative average over normal fitting graphs',
         control_prespecified_after_observing_initial_seed_instability=True,
         independent_attack_confirmation=False,elapsed_seconds=time.monotonic()-started))
    seal=json.loads((source/'SCORE_SEAL.json').read_text(encoding='utf-8'))
    dump(out/'SCORE_SEAL.json',dict(seal,variant='EDAPT-normalization-control',threshold=threshold,
         source_checkpoint=str(source/'checkpoint.pt'),source_checkpoint_sha256=checkpoint_hash,
         code_sha256=sha(__file__),score_files={name:sha(out/name) for name in
         ('checkpoint.pt','TARGET_SCORES.npz','REFERENCE_COMPONENTS.npz','NORMALIZATION_AUDIT.json')}))
    print('NORMALIZATION_CONTROL_FROZEN',ds,seed,flush=True)
    del model,fit,before;torch.cuda.empty_cache()


def main():
    plan=json.loads((ROOT/'NORMALIZATION_CONTROL_PLAN.json').read_text(encoding='utf-8'))
    for ds in plan['datasets']:
        for seed in plan['seeds']:
            print('RUN_NORMAL_ONLY_CONTROL',ds,seed,flush=True);run(ds,seed)


if __name__=='__main__':
    sys.addaudithook(forbid_labels)
    try:main()
    except Exception as error:dump(ROOT/'audit/NORMALIZATION_CONTROL_FAILURE.json',dict(error=repr(error)));raise
