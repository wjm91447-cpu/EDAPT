"""Endpoint-type-conditioned nonedges on the licensed masked-GAT backbone."""
import torch
from legacy_core.src.model.autoencoder import RECALModel


class TypedLinkModel(RECALModel):
    def __init__(self,n_feat,n_rel,cfg):
        super().__init__(n_feat,n_rel,cfg)
        self.negative_mode=cfg['model']['negative_mode']
        self.sampler_seed=int(cfg['model']['sampler_seed'])
        self._sampler_generators={};self._pending_sampler_states={};self._normal_graph_cache={}
        self.last_negative_stats={}

    def _generator(self,device,kind):
        key=str(device)+'/'+kind
        if key not in self._sampler_generators:
            g=torch.Generator(device=device).manual_seed(self.sampler_seed+(17001 if kind=='positive' else 31001))
            if key in self._pending_sampler_states:g.set_state(self._pending_sampler_states.pop(key))
            self._sampler_generators[key]=g
        return self._sampler_generators[key]

    def get_extra_state(self):
        return dict(self._pending_sampler_states,**{k:g.get_state() for k,g in self._sampler_generators.items()})

    def set_extra_state(self,state):
        self._pending_sampler_states=dict(state);self._sampler_generators={}

    def pairs(self,g):
        n=g.num_nodes;device=g.x.device;key=(g.tag,n,g.num_edges,str(device))
        if key not in self._normal_graph_cache:
            observed=torch.unique(g.edge_index[0].to(torch.int64)*n+g.edge_index[1].to(torch.int64),sorted=True)
            types={int(t):torch.nonzero(g.ntype==t,as_tuple=False).flatten() for t in torch.unique(g.ntype)}
            self._normal_graph_cache[key]=(observed,types)
        observed,types=self._normal_graph_cache[key]
        count=min(10000,n,g.num_edges);positive_generator=self._generator(device,'positive');negative_generator=self._generator(device,'negative')
        chosen=torch.randperm(g.num_edges,device=device,generator=positive_generator)[:count];positive=g.edge_index[:,chosen].to(torch.int64)
        negative=torch.zeros_like(positive);valid=torch.zeros(count,dtype=torch.bool,device=device)
        for _ in range(32):
            pending=torch.nonzero(~valid,as_tuple=False).flatten()
            if not len(pending):break
            proposal=torch.empty((2,len(pending)),device=device,dtype=torch.int64)
            for endpoint in (0,1):
                if self.negative_mode=='uniform':
                    proposal[endpoint]=torch.randint(n,(len(pending),),device=device,generator=negative_generator)
                else:
                    native=g.ntype[positive[endpoint,pending]]
                    for kind,members in types.items():
                        slots=torch.nonzero(native==kind,as_tuple=False).flatten()
                        if len(slots):proposal[endpoint,slots]=members[torch.randint(len(members),(len(slots),),device=device,generator=negative_generator)]
            hashes=proposal[0]*n+proposal[1];where=torch.searchsorted(observed,hashes)
            exists=(where<len(observed))&(observed[where.clamp_max(len(observed)-1)]==hashes)
            accepted=~exists;slots=pending[accepted];negative[:,slots]=proposal[:,accepted];valid[slots]=True
        self.last_negative_stats=dict(mode=self.negative_mode,requested=count,accepted=int(valid.sum()),omitted_training_positives=int((~valid).sum()))
        return positive[:,valid],negative[:,valid]

    def _link_pred_loss(self,g,encoded):
        positive,negative=self.pairs(g)
        if not positive.shape[1]:return encoded.sum()*0
        src=encoded[torch.cat((positive[0],negative[0]))];dst=encoded[torch.cat((positive[1],negative[1]))]
        prediction=self.edge_recon_fc(torch.cat((src,dst),-1)).squeeze(-1)
        truth=torch.cat((prediction.new_ones(positive.shape[1]),prediction.new_zeros(negative.shape[1])))
        return self.recon_loss(prediction,truth)
