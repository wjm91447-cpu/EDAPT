"""Load verified author weights into the retained operation-compatible encoder."""
from unified import ROOT,RECALModel,sha
from pathlib import Path
import json
import torch

SOURCE=ROOT/'upstream_magic'


def load(ds,device='cpu'):
    meta=json.loads((ROOT/'data'/ds/'MANIFEST.json').read_text(encoding='utf-8'))
    path=SOURCE/'checkpoints'/f'checkpoint-{ds}.pt'
    receipt=next(r for r in json.loads((ROOT/'audit/R3_OFFICIAL_ARTIFACT_HASH_VERIFICATION.json').read_text(encoding='utf-8')) if r['path']==path.relative_to(SOURCE).as_posix())
    if not receipt['matches_current_official'] or sha(path)!=receipt['local_sha256']:raise ValueError('Author checkpoint hash mismatch')
    state=torch.load(path,map_location=device,weights_only=False)
    hidden=state['encoder.gats.0.fc.weight'].shape[0]
    layers=len({k.split('.')[2] for k in state if k.startswith('encoder.gats.')})
    cfg=dict(model=dict(hidden=hidden,n_layers=layers,n_heads=4,decoder='shared_gat',use_link_pred=True,alpha_l=3,
        edge_conditioning=True,embedding_view='last_layer',activation='prelu',feat_drop=.1,attn_drop=0.,negative_slope=.2,residual=True,norm='none'))
    model=RECALModel(meta['node_types'],meta['relations'],cfg).to(device)
    discarded={k:list(v.shape) for k,v in state.items() if '.fc_node_embedding.' in k}
    filtered={k:v for k,v in state.items() if '.fc_node_embedding.' not in k}
    model.load_state_dict(filtered,strict=True);model.eval()
    return model,dict(checkpoint=str(path),sha256=sha(path),hidden=hidden,layers=layers,unused_upstream_parameters_removed=discarded)
